import shutil, subprocess
from pathlib import Path
import matplotlib.pyplot as plt, pandas as pd

RESULTS_DIR, FIGURES_DIR = Path("results"), Path("figures")
JULIA_SRC = Path("src/multi_circuit_integration.jl")

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True); FIGURES_DIR.mkdir(exist_ok=True)
    regime_csv = RESULTS_DIR / "regime_comparison.csv"
    grid_csv = RESULTS_DIR / "integration_grid.csv"
    assert shutil.which("julia") and JULIA_SRC.exists(), "Julia runtime and src/multi_circuit_integration.jl required."
    subprocess.run(["julia", str(JULIA_SRC), str(regime_csv), str(grid_csv)], check=True)

    df_r = pd.read_csv(regime_csv)
    df_g = pd.read_csv(grid_csv)
    piv_acc = df_g.pivot(index="gain_mod", columns="coherence", values="accuracy")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=300)

    axes[0].bar(df_r["regime"], df_r["accuracy"], color=["#457b9d", "#2a9d8f"])
    axes[0].set_title("A. Accuracy Across Regimes", fontweight="bold", loc="left")
    axes[0].set_ylabel("Choice Accuracy"); axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)

    axes[1].bar(df_r["regime"], df_r["mean_confidence"], color=["#d95f02", "#1f77b4"])
    axes[1].set_title("B. Confidence Across Regimes", fontweight="bold", loc="left")
    axes[1].set_ylabel("Mean Confidence"); axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)

    im = axes[2].imshow(piv_acc.values, origin="lower", aspect="auto", cmap="plasma",
                        extent=[piv_acc.columns.min(), piv_acc.columns.max(), piv_acc.index.min(), piv_acc.index.max()])
    axes[2].set_title("C. Integrated Accuracy: Gain vs. Coherence", fontweight="bold", loc="left")
    axes[2].set_xlabel("Coherence"); axes[2].set_ylabel("Gain Modulation")
    cbar = plt.colorbar(im, ax=axes[2]); cbar.set_label("Accuracy")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "circuit10_multi_circuit_integration.png", bbox_inches="tight")
    print("Completed circuit-10 multi-circuit integration benchmark.")

if __name__ == "__main__":
    main()
