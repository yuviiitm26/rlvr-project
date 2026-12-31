"""
Paired Evaluation Comparison & Statistical Report Generator (rlvr-compare).

Compares two `eval_rlvr.py` JSON reports (e.g. Base vs. RLVR fine-tuned) and outputs:
  - Headline metric deltas (Pass@1, Pass@K, Self-Correction Lift, Format Compliance, Reward)
  - Paired problem-level win/loss breakdown (exact problem IDs flipped Fail->Pass vs Pass->Fail)
  - Continuity-corrected McNemar's chi-squared statistic on paired outcomes
  - Ready-to-paste Markdown table (`--output_md`) and optional comparison chart (`--output_png`)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_eval_report(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Evaluation report not found: {path}")
    return json.loads(p.read_text(encoding="utf-8"))


def compute_paired_comparison(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute paired Pass@K win/loss breakdown and McNemar's chi-squared."""
    b_records = {r["id"]: r for r in before.get("records", []) if "id" in r}
    a_records = {r["id"]: r for r in after.get("records", []) if "id" in r}
    shared_ids = sorted(set(b_records.keys()) & set(a_records.keys()))

    both_pass: List[str] = []
    both_fail: List[str] = []
    gained: List[str] = []
    regressed: List[str] = []

    for pid in shared_ids:
        b_ok = bool(b_records[pid].get("solved", False))
        a_ok = bool(a_records[pid].get("solved", False))
        if b_ok and a_ok:
            both_pass.append(pid)
        elif not b_ok and not a_ok:
            both_fail.append(pid)
        elif not b_ok and a_ok:
            gained.append(pid)
        else:
            regressed.append(pid)

    discordant = len(gained) + len(regressed)
    if discordant > 0:
        # Continuity-corrected McNemar chi-squared (1 df)
        mcnemar_chi2 = ((max(0.0, abs(len(gained) - len(regressed)) - 1.0)) ** 2) / discordant
    else:
        mcnemar_chi2 = 0.0

    return {
        "shared_problems": len(shared_ids),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "gained": gained,
        "regressed": regressed,
        "mcnemar_chi2": round(mcnemar_chi2, 4),
    }


def format_markdown_report(
    before: Dict[str, Any],
    after: Dict[str, Any],
    before_label: str = "Base",
    after_label: str = "RLVR",
) -> str:
    """Render a publication-ready Markdown comparison report."""
    paired = compute_paired_comparison(before, after)

    def _pct(d: Dict[str, Any], key: str) -> str:
        val = d.get(key)
        return f"{val * 100:.1f}%" if isinstance(val, (int, float)) else "N/A"

    def _delta_pts(key: str) -> str:
        bv, av = before.get(key), after.get(key)
        if isinstance(bv, (int, float)) and isinstance(av, (int, float)):
            diff = (av - bv) * 100.0
            return f"{'+' if diff >= 0 else ''}{diff:.1f} pts"
        return "N/A"

    def _delta_num(key: str) -> str:
        bv, av = before.get(key), after.get(key)
        if isinstance(bv, (int, float)) and isinstance(av, (int, float)):
            diff = av - bv
            return f"{'+' if diff >= 0 else ''}{diff:.3f}"
        return "N/A"

    lines = [
        f"## RLVR Evaluation Comparison: {before_label} vs. {after_label}",
        "",
        f"| Metric | {before_label} | {after_label} | Delta |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Pass@1 (1st attempt)** | {_pct(before, 'pass_at_1')} | {_pct(after, 'pass_at_1')} | {_delta_pts('pass_at_1')} |",
        f"| **Pass@K (multi-turn)** | {_pct(before, 'pass_at_k')} | {_pct(after, 'pass_at_k')} | {_delta_pts('pass_at_k')} |",
        f"| **Self-Correction Lift** | {_pct(before, 'self_correction_lift')} | {_pct(after, 'self_correction_lift')} | {_delta_pts('self_correction_lift')} |",
        f"| **Turn-1 Format Compliance** | {_pct(before, 'format_compliance_t1')} | {_pct(after, 'format_compliance_t1')} | {_delta_pts('format_compliance_t1')} |",
        f"| **Mean Final Reward** | {before.get('mean_final_reward', 'N/A')} | {after.get('mean_final_reward', 'N/A')} | {_delta_num('mean_final_reward')} |",
        "",
    ]

    if paired["shared_problems"] > 0:
        lines.extend(
            [
                f"### Paired Problem Breakdown ({paired['shared_problems']} shared problems)",
                f"- **Both Passed:** {len(paired['both_pass'])}",
                f"- **Both Failed:** {len(paired['both_fail'])}",
                f"- **Gained (Fail → Pass):** {len(paired['gained'])}"
                + (f" — `{', '.join(paired['gained'][:10])}`" if paired["gained"] else ""),
                f"- **Regressed (Pass → Fail):** {len(paired['regressed'])}"
                + (f" — `{', '.join(paired['regressed'][:10])}`" if paired["regressed"] else ""),
                f"- **McNemar's χ² (continuity-corrected):** `{paired['mcnemar_chi2']}`",
                "",
            ]
        )

    return "\n".join(lines)


def save_comparison_chart(
    before: Dict[str, Any],
    after: Dict[str, Any],
    output_png: str,
    before_label: str = "Base",
    after_label: str = "RLVR",
) -> None:
    """Save a clean grouped bar chart comparing Base vs. RLVR percentages."""
    import matplotlib.pyplot as plt
    import numpy as np

    metrics = [
        ("Pass@1", "pass_at_1"),
        ("Pass@K", "pass_at_k"),
        ("Self-Corr Lift", "self_correction_lift"),
        ("T1 Format", "format_compliance_t1"),
    ]
    labels = [m[0] for m in metrics]
    b_vals = [float(before.get(m[1], 0.0)) * 100.0 for m in metrics]
    a_vals = [float(after.get(m[1], 0.0)) * 100.0 for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    rects1 = ax.bar(x - width / 2, b_vals, width, label=before_label, color="#64748B")
    rects2 = ax.bar(x + width / 2, a_vals, width, label=after_label, color="#2563EB")

    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"{before_label} vs. {after_label} Evaluation Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(105, max(b_vals + a_vals) + 12))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    for rects in (rects1, rects2):
        for r in rects:
            h = r.get_height()
            ax.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)
    print(f"[Compare] Saved comparison chart to: {output_png}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two RLVR evaluation JSON reports.")
    parser.add_argument("--before", type=str, required=True, help="Baseline eval JSON path.")
    parser.add_argument("--after", type=str, required=True, help="Fine-tuned eval JSON path.")
    parser.add_argument("--before_label", type=str, default="Base", help="Display label for baseline.")
    parser.add_argument("--after_label", type=str, default="RLVR", help="Display label for fine-tuned model.")
    parser.add_argument("--output_md", type=str, default=None, help="Optional path to save Markdown report.")
    parser.add_argument("--output_png", type=str, default=None, help="Optional path to save bar chart PNG.")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    before = load_eval_report(args.before)
    after = load_eval_report(args.after)

    md = format_markdown_report(before, after, args.before_label, args.after_label)
    print(md)

    if args.output_md:
        Path(args.output_md).write_text(md, encoding="utf-8")
        print(f"[Compare] Saved Markdown report to: {args.output_md}")

    if args.output_png:
        save_comparison_chart(before, after, args.output_png, args.before_label, args.after_label)


if __name__ == "__main__":
    main()
