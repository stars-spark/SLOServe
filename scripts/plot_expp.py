#!/usr/bin/env python3
"""Render ExpP (3-tier overload defense) Pareto frontier and SLO table from aggregate JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load(path: Path) -> list[dict[str, object]]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aggregate",
        type=Path,
        default=Path("results/raw/expP-v100-3tier-pareto/expP-aggregate.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/figures/expP-pareto.png"),
    )
    args = parser.parse_args()

    rows = _load(args.aggregate)
    labels = [str(r["mode"]) for r in rows]
    x = [float(r["token_utility_mean"]) for r in rows]
    xerr = [float(r["token_utility_std"]) for r in rows]
    y = [float(r["goodput_rps_mean"]) for r in rows]
    yerr = [float(r["goodput_rps_std"]) for r in rows]
    inter = [float(r["slo_interactive_mean"]) for r in rows]
    inter_err = [float(r["slo_interactive_std"]) for r in rows]
    early = [float(r["early_reject_rate_mean"]) for r in rows]
    clip = [float(r["clip_rate_mean"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    cmap = plt.get_cmap("viridis")
    for i, label in enumerate(labels):
        color = cmap(i / max(1, len(labels) - 1))
        ax1.errorbar(
            x[i],
            y[i],
            xerr=xerr[i],
            yerr=yerr[i],
            fmt="o",
            markersize=9,
            color=color,
            ecolor=color,
            capsize=3,
            label=label,
        )
        ax1.annotate(
            label,
            (x[i], y[i]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            color=color,
        )
    ax1.set_xlabel("Token utility (realized / requested tokens)")
    ax1.set_ylabel("Effective goodput (SLO-met requests / s)")
    ax1.set_title("ExpP: Goodput vs Token Utility (3 seeds, mean ± std)")
    ax1.set_xlim(0.0, 1.1)
    ax1.grid(alpha=0.3)

    positions = list(range(len(labels)))
    ax2.bar(
        positions,
        inter,
        yerr=inter_err,
        capsize=3,
        color="#4C72B0",
        label="Interactive SLO",
    )
    ax2.bar(
        positions,
        early,
        bottom=[v + e for v, e in zip(inter, inter_err, strict=True)],
        color="#DD8452",
        label="Early-reject rate",
    )
    ax2.bar(
        positions,
        clip,
        bottom=[v + e + c for v, e, c in zip(inter, inter_err, early, strict=True)],
        color="#55A868",
        label="Clip rate",
    )
    ax2.set_xticks(positions)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Rate")
    ax2.set_title("ExpP: SLO attainment and defense trigger rates")
    ax2.set_ylim(0.0, 1.35)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    print(f"Wrote {args.out}")

    header = (
        "| mode | interactive SLO | overall SLO | goodput (rps) | TTFT P99 (s) | "
        "early-reject | clip rate | token utility |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['slo_interactive_mean']:.3f} ± {r['slo_interactive_std']:.3f} | "
            f"{r['slo_overall_mean']:.3f} ± {r['slo_overall_std']:.3f} | "
            f"{r['goodput_rps_mean']:.3f} ± {r['goodput_rps_std']:.3f} | "
            f"{r['ttft_p99_s_mean']:.2f} ± {r['ttft_p99_s_std']:.2f} | "
            f"{r['early_reject_rate_mean']:.3f} ± {r['early_reject_rate_std']:.3f} | "
            f"{r['clip_rate_mean']:.3f} ± {r['clip_rate_std']:.3f} | "
            f"{r['token_utility_mean']:.3f} ± {r['token_utility_std']:.3f} |"
        )
    print(header + "\n".join(lines))
    args.out.with_suffix(".md").write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
