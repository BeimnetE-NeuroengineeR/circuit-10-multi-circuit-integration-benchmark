# circuit-10-multi-circuit-integration-benchmark

## Executive Summary

This project benchmarks an integrated two-population decision circuit uniting sensory evidence (`coherence`), neuromodulatory gain (`gain_mod`), conflict-driven cognitive control (`ctrl_gain`), and value/working-memory bias (`value_bias`) across baseline low-coherence and guided high-coherence regimes.

Guided high-coherence integration increases choice accuracy (`1.0000` vs. `0.6870`), accelerates reaction time (`0.2249 s` vs. `0.3332 s`), raises confidence (`0.9263` vs. `0.8718`), and lowers mean peak conflict (`0.3131` vs. `0.5468`), passing all verification and shuffled-null checks.

## Method & Verification

- **Simulation engine (`src/multi_circuit_integration.jl`)**: Integrates competing NMDA gating variables (`s1`, `s2`), AMPA-filtered noise, conflict-driven control (`ctrl`), gain modulation, and value bias in Julia.
- **Runner & plotting (`scripts/run_circuit10.py`)**: Executes the regime comparison and coherence-by-gain grid, saving `results/regime_comparison.csv`, `results/integration_grid.csv`, and `figures/circuit10_multi_circuit_integration.png`.
- **Verification gate (`tests/verify_circuit10.py`)**: Verifies accuracy and confidence gains in the guided high-coherence regime against a shuffled-null baseline and checks grid probability bounds.

## Reference

- Wong-Lin, K., & colleagues on integrated attractor decision circuits, neuromodulation, confidence, conflict control, and value-based choice.

## Reproducibility

```bash
python3 scripts/run_circuit10.py
python3 tests/verify_circuit10.py
```

![circuit-10 Multi-Circuit Integration Benchmark](figures/circuit10_multi_circuit_integration.png)
