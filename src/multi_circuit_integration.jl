using LinearAlgebra, Statistics, Random, Printf

const A_GAIN = 270.0
const B_THRESH = 108.0
const D_TIME = 0.154
const GAMMA = 0.641
const TAU_S = 0.100
const TAU_AMPA = 0.002
const I0 = 0.3255
const MU0 = 30.0
const JA_EXT = 0.00052

function transfer_f(x::Float64)
    num = A_GAIN * x - B_THRESH
    abs(num) < 1e-9 && return 1.0 / D_TIME
    return num / (1.0 - exp(-D_TIME * num))
end

function simulate_integrated_trial(coh::Float64, gain_mod::Float64, ctrl_gain::Float64, value_bias::Float64, sigma_noise::Float64, rng::AbstractRNG)
    dt = 0.0005
    t_stim_on = 0.20
    t_max = 1.60
    n_steps = Int(round(t_max / dt))

    s1 = 0.10
    s2 = 0.10
    ctrl = 0.0
    i_eta1 = 0.0
    i_eta2 = 0.0
    sqrt_dt_ratio = sqrt(dt / TAU_AMPA)

    j_self = 0.2609
    j_cross = 0.0497
    thresh_hz = 15.0

    decided = false
    choice = 0
    rt = t_max - t_stim_on
    peak_conflict = 0.0

    for step in 1:n_steps
        t = step * dt
        stim_active = t >= t_stim_on ? 1.0 : 0.0

        topdown = 1.0 + ctrl_gain * ctrl
        i_stim1 = stim_active * gain_mod * topdown * JA_EXT * MU0 * (1.0 + coh + value_bias)
        i_stim2 = stim_active * gain_mod * JA_EXT * MU0 * (1.0 - coh - value_bias)

        i_eta1 += (-i_eta1 * dt / TAU_AMPA) + sigma_noise * sqrt_dt_ratio * randn(rng)
        i_eta2 += (-i_eta2 * dt / TAU_AMPA) + sigma_noise * sqrt_dt_ratio * randn(rng)

        x1 = j_self * s1 - j_cross * s2 + I0 + i_stim1 + i_eta1
        x2 = j_self * s2 - j_cross * s1 + I0 + i_stim2 + i_eta2

        r1 = transfer_f(x1)
        r2 = transfer_f(x2)

        conflict_inst = (r1 * r2) / 400.0
        if conflict_inst > peak_conflict
            peak_conflict = conflict_inst
        end
        ctrl = clamp(ctrl + (-ctrl / 0.25 + conflict_inst) * dt, 0.0, 1.0)

        ds1 = (-s1 / TAU_S + (1.0 - s1) * GAMMA * r1) * dt
        ds2 = (-s2 / TAU_S + (1.0 - s2) * GAMMA * r2) * dt
        s1 = clamp(s1 + ds1, 0.0, 1.0)
        s2 = clamp(s2 + ds2, 0.0, 1.0)

        if !decided && stim_active > 0.5 && (r1 >= thresh_hz || r2 >= thresh_hz)
            choice = r1 >= r2 ? 1 : 2
            rt = t - t_stim_on
            decided = true
        end
    end

    if !decided
        choice = s1 >= s2 ? 1 : 2
    end
    is_correct = (choice == 1) ? 1.0 : 0.0
    margin = abs(s1 - s2)
    confidence = clamp(0.55 + 0.65 * margin - 0.15 * rt, 0.05, 0.99)
    return is_correct, rt, confidence, peak_conflict
end

function run_regime_comparison(out_csv::String)
    regimes = [
        ("baseline_low_coh", 0.04, 1.00, 0.10, 0.00, 0.022),
        ("guided_high_coh", 0.18, 1.12, 0.45, 0.06, 0.018)
    ]
    seeds = [11, 22, 33, 44]
    n_trials = 250
    open(out_csv, "w") do io
        println(io, "regime,accuracy,mean_rt_sec,mean_confidence,mean_peak_conflict")
        for (name, coh, gmod, cgain, vbias, sig) in regimes
            acc_l = Float64[]; rt_l = Float64[]; cf_l = Float64[]; pk_l = Float64[]
            for s in seeds
                rng = MersenneTwister(s + Int(round(coh * 1000)) + Int(round(cgain * 100)))
                cs = Float64[]; rts = Float64[]; cfs = Float64[]; pks = Float64[]
                for _ in 1:n_trials
                    ic, rt, cf, pk = simulate_integrated_trial(coh, gmod, cgain, vbias, sig, rng)
                    push!(cs, ic); push!(rts, rt); push!(cfs, cf); push!(pks, pk)
                end
                push!(acc_l, mean(cs)); push!(rt_l, mean(rts)); push!(cf_l, mean(cfs)); push!(pk_l, mean(pks))
            end
            @printf(io, "%s,%.6f,%.6f,%.6f,%.6f\n", name, mean(acc_l), mean(rt_l), mean(cf_l), mean(pk_l))
        end
    end
end

function run_integration_grid(out_csv::String)
    cohs = [0.04, 0.09, 0.15, 0.22]
    gains = [0.95, 1.02, 1.10, 1.18]
    seeds = [101, 202, 303]
    n_trials = 120
    open(out_csv, "w") do io
        println(io, "coherence,gain_mod,accuracy,mean_rt_sec,mean_confidence")
        for c in cohs, g in gains
            acc_a = 0.0; rt_a = 0.0; cf_a = 0.0
            for s in seeds
                rng = MersenneTwister(s + Int(round(c * 1000)) + Int(round(g * 1000)))
                for _ in 1:n_trials
                    ic, rt, cf, _ = simulate_integrated_trial(c, g, 0.30, 0.04, 0.020, rng)
                    acc_a += ic; rt_a += rt; cf_a += cf
                end
            end
            denom = Float64(length(seeds) * n_trials)
            @printf(io, "%.4f,%.4f,%.6f,%.6f,%.6f\n", c, g, acc_a / denom, rt_a / denom, cf_a / denom)
        end
    end
end

function main()
    length(ARGS) < 2 && error("Usage: julia multi_circuit_integration.jl <regime_csv> <grid_csv>")
    run_regime_comparison(ARGS[1])
    run_integration_grid(ARGS[2])
end

main()
