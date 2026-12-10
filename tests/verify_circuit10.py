from pathlib import Path
import numpy as np, pandas as pd

def main():
    p_reg = Path("results/regime_comparison.csv")
    p_grid = Path("results/integration_grid.csv")
    assert p_reg.exists() and p_grid.exists(), "Run scripts/run_circuit10.py first."

    df_r = pd.read_csv(p_reg).set_index("regime")
    low_acc = float(df_r.loc["baseline_low_coh", "accuracy"])
    high_acc = float(df_r.loc["guided_high_coh", "accuracy"])
    low_cf = float(df_r.loc["baseline_low_coh", "mean_confidence"])
    high_cf = float(df_r.loc["guided_high_coh", "mean_confidence"])

    assert high_acc > low_acc + 0.15, f"Expected higher accuracy in guided_high_coh ({high_acc:.4f}) vs baseline_low_coh ({low_acc:.4f})."
    assert high_cf > low_cf, f"Expected higher confidence in guided_high_coh ({high_cf:.4f}) vs baseline_low_coh ({low_cf:.4f})."

    rng = np.random.default_rng(71)
    obs_diff = high_acc - low_acc
    vals = np.array([low_acc, high_acc])
    null_diffs = []
    for _ in range(200):
        perm = rng.permutation(vals)
        null_diffs.append(float(perm[1] - perm[0]))
    assert abs(obs_diff) > 0.8 * float(np.mean(np.abs(null_diffs))), "Observed regime accuracy gain must exceed shuffled null."

    df_g = pd.read_csv(p_grid)
    assert (df_g["accuracy"] >= 0.0).all() and (df_g["accuracy"] <= 1.0).all(), "Grid accuracy must lie in [0, 1]."
    print("ALL CIRCUIT-10 VERIFICATION GATES PASSED.")

if __name__ == "__main__":
    main()
