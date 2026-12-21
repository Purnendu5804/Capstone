"""IEEE-column-width matplotlib figure generation for E2, E3, and E4 results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-friendly palette
_POLICY_STYLES: dict[str, dict[str, Any]] = {
    "p0": {"label": "P0 (FIFO)", "color": "#7f7f7f", "linestyle": ":", "linewidth": 1.4},
    "p1": {"label": "P1 (Heavy-only)", "color": "#d62728", "linestyle": "--", "linewidth": 1.4},
    "p2": {"label": "P2 (Filter)", "color": "#ff7f0e", "linestyle": "-.", "linewidth": 1.4},
    "p3": {"label": "P3 (Prioritize)", "color": "#1f77b4", "linestyle": "-", "linewidth": 1.8},
    "oracle": {"label": "Oracle", "color": "#2ca02c", "linestyle": "-", "linewidth": 1.4},
}

_SCORER_STYLES: dict[str, dict[str, Any]] = {
    "s1": {"label": "S1 (Var)", "color": "#ff7f0e", "marker": "o"},
    "s2": {"label": "S2 (Sobel-dens)", "color": "#1f77b4", "marker": "s"},
    "s2_mean": {"label": "S2 (Sobel-mean)", "color": "#9467bd", "marker": "^"},
    "s3": {"label": "S3 (ML)", "color": "#2ca02c", "marker": "D"},
}


def _configure_ieee_style() -> None:
    """Apply clean publication-ready IEEE typography settings."""
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_e3_main(
    curves_by_policy: Mapping[str, tuple[np.ndarray, np.ndarray]],
    out_pdf: Path | str,
    out_png: Path | str | None = None,
    bandwidth_label: str = "30% BW",
) -> Path:
    """Plot IEEE single-column (3.5 in) cumulative fraction of V delivered over time."""
    _configure_ieee_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.55))

    max_t = 0.0
    for times, _ in curves_by_policy.values():
        if len(times) > 0:
            max_t = max(max_t, float(times[-1]))
    if max_t <= 0.0:
        max_t = 1.0

    for policy in ("p0", "p1", "p2", "p3", "oracle"):
        if policy not in curves_by_policy:
            continue
        times, fracs = curves_by_policy[policy]
        style = _POLICY_STYLES.get(policy, {"label": policy.upper()})
        if len(times) == 0:
            ax.plot([0.0, max_t], [0.0, 0.0], **style)
        else:
            xs = np.concatenate(([0.0], times, [max_t]))
            ys = np.concatenate(([0.0], fracs, [fracs[-1]]))
            ax.step(xs, ys, where="post", **style)

    ax.axhline(0.9, color="#444444", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(max_t * 0.02, 0.92, "90% of V", fontsize=6.5, color="#444444")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cumulative fraction of V delivered")
    ax.set_title(f"E3: Value Delivery Over Time ({bandwidth_label})")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0.0, max_t * 1.02)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.6)

    pdf_path = Path(out_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    if out_png is not None:
        png_path = Path(out_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def plot_e2e4_sweeps(
    e2_rows: Sequence[dict[str, Any]],
    e4_rows: Sequence[dict[str, Any]],
    out_pdf: Path | str,
    out_png: Path | str | None = None,
) -> Path:
    """Plot IEEE double-column (7.16 in) two-panel summary for E2 and E4 sweeps."""
    _configure_ieee_style()
    fig, (ax_e2, ax_e4) = plt.subplots(1, 2, figsize=(7.16, 2.65))

    # Panel (a): E2 Compute-budget sweep (P1 vs P3)
    for policy in ("p1", "p3"):
        p_rows = sorted(
            (r for r in e2_rows if r["policy"] == policy),
            key=lambda r: float(r["budget_fraction"]),
        )
        if not p_rows:
            continue
        xs = [float(r["budget_fraction"]) * 100.0 for r in p_rows]
        ys = [float(r["valuable_recall_by_deadline"]) for r in p_rows]
        style = _POLICY_STYLES[policy]
        ax_e2.plot(xs, ys, marker="o", markersize=4, **style)

    ax_e2.set_xlabel("Compute Budget (% of full heavy cost)")
    ax_e2.set_ylabel("Valuable-Tile Recall by Deadline")
    ax_e2.set_title("(a) E2: Compute-Budget Sweep")
    ax_e2.set_xticks([25, 50, 75, 100])
    ax_e2.set_ylim(0.0, 1.05)
    ax_e2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax_e2.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel (b): E4 Scorer latency vs tile size
    for scorer_name in ("s1", "s2", "s2_mean", "s3"):
        s_rows = sorted(
            (r for r in e4_rows if r["scorer"] == scorer_name),
            key=lambda r: int(r["tile_size"]),
        )
        if not s_rows:
            continue
        xs = [int(r["tile_size"]) for r in s_rows]
        ys = [max(float(r["median_ms"]), 1e-4) for r in s_rows]
        style = _SCORER_STYLES.get(scorer_name, {"label": scorer_name, "marker": "o"})
        ax_e4.plot(xs, ys, linewidth=1.5, markersize=4, **style)

    ax_e4.set_xlabel("Tile Size (px)")
    ax_e4.set_ylabel("Median Latency per Tile (ms)")
    ax_e4.set_title("(b) E4: Scorer Latency vs. Tile Size")
    tile_sizes = sorted({int(r["tile_size"]) for r in e4_rows})
    if tile_sizes:
        ax_e4.set_xticks(tile_sizes)
    ax_e4.set_yscale("log")
    ax_e4.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax_e4.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.8)

    pdf_path = Path(out_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    if out_png is not None:
        png_path = Path(out_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pdf_path
