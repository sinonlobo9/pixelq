"""Re-plot the original v1 Colab runs (results/v1_colab/*.json) honestly.

python -m pixelq.report_v1
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

V1 = Path("results/v1_colab")
RUNS = {
    "baseline (lr 2.5e-4, γ 0.99, ε→0.05 over 300k)": "amidar_metrics_baseline.json",
    "re-run of baseline settings": "amidar_metrics_a2.5e-4_g0.99.json",
    "lr 1e-4, γ 0.95": "amidar_metrics_a1e-4_g0.95.json",
    "Boltzmann τ = 0.7": "amidar_metrics_boltz_tau0.7.json",
    "ε→0.01 over 600k": "amidar_metrics_eps_1.0_to_0.01_over_600k.json",
}


def main(out: str = "results/figures") -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(out).mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    summary = {}
    for label, fname in RUNS.items():
        m = json.loads((V1 / fname).read_text())
        r = np.array(m["rewards"])
        ma = np.convolve(r, np.ones(25) / 25, mode="valid")
        ax1.plot(ma, label=label, lw=1.2)
        cum_steps = np.cumsum(m["steps"])
        ax2.plot(cum_steps, m["eps"], lw=1.2)
        summary[label] = {
            "episodes": len(r),
            "total_agent_steps": int(cum_steps[-1]),
            "final_epsilon": round(m["eps"][-1], 3),
            "mean_return_last_50": round(float(r[-50:].mean()), 2),
        }
    ax1.set(xlabel="episode", ylabel="clipped return (25-ep moving avg)", title="v1 training runs (single seed each)")
    ax1.legend(fontsize=7)
    ax2.axhline(0.05, ls="--", c="gray", lw=1)
    ax2.set(xlabel="agent steps", ylabel="ε", title="Exploration never finished: ε ≈ 0.36–0.70 at the end")
    fig.tight_layout()
    fig.savefig(Path(out) / "v1_training.png", dpi=150)
    plt.close(fig)
    (V1 / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
