"""Part 7: markdown tables for docs/FLYBRAIN_RESULTS.md, straight from part5_results.json.

    python scripts/flybrain/part7_tables.py
Writes test_runs/flybrain/part7_tables.md. Seeded methods: mean (sd) over 5 seeds.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "test_runs/flybrain/part5_results.json").read_text(encoding="utf-8"))
GROUPS = [("real_A", "Real MaleCNS, mapping A (5 seeds)"), ("real_B", "Real MaleCNS, mapping B"),
          ("random", "Random graph (5 seeds)"), ("shuffled", "Shuffled real graph (5 seeds)"),
          ("zscore", "Z-score baseline"), ("isolation_forest", "IsolationForest")]
TYPES = ("spike", "drift", "stuck", "impossible")


def members(ds, g):
    return [k for k in ds["methods"] if k == g or (g in ("real_A", "random", "shuffled") and k.startswith(g)
                                                    and k[len(g):].isdigit())]


def cell(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.3f} ({v.std(ddof=1):.3f})" if len(v) > 1 else f"{v[0]:.3f}"


def get(ds, g, path):
    out = []
    for k in members(ds, g):
        x = ds["methods"][k]
        for p in path:
            x = x[p]
        out.append(x)
    return out


def main():
    lines = []
    names = list(R["datasets"])
    lines.append("### Main table: injected anomalies, test slices\n")
    lines.append("| Method | " + " | ".join(f"{n} AUROC | {n} AUPRC | {n} recall@1%FA" for n in names) + " |")
    lines.append("|---|" + "---|" * (3 * len(names)))
    for g, label in GROUPS:
        row = [label]
        for n in names:
            ds = R["datasets"][n]
            for m in ("auroc", "auprc", "recall_at_1pct_fa"):
                row.append(cell(get(ds, g, ["injected", m])))
        lines.append("| " + " | ".join(row) + " |")
    for n in names:
        ds = R["datasets"][n]
        types = [t for t in TYPES if t in ds["methods"]["zscore"]["by_type"]]
        lines.append(f"\n### {n}: by anomaly type (AUROC / AUPRC / recall@1%FA)\n")
        lines.append("| Method | " + " | ".join(types) + (" | real mildew events" if "real_events" in
                                                          ds["methods"]["zscore"] else "") + " |")
        lines.append("|---|" + "---|" * (len(types) + ("real_events" in ds["methods"]["zscore"])))
        for g, label in GROUPS:
            row = [label]
            for t in types:
                row.append(" / ".join(cell(get(ds, g, ["by_type", t, m])) for m in
                                      ("auroc", "auprc", "recall_at_1pct_fa")))
            if "real_events" in ds["methods"]["zscore"]:
                row.append(" / ".join(cell(get(ds, g, ["real_events", m])) for m in
                                      ("auroc", "auprc", "recall_at_1pct_fa")))
            lines.append("| " + " | ".join(row) + " |")
    lines.append("\n### Deployed view: threshold from validation normals (p99)\n")
    lines.append("| Method | " + " | ".join(f"{n} false alarms | {n} recall" for n in names) + " |")
    lines.append("|---|" + "---|" * (2 * len(names)))
    for g, label in GROUPS:
        row = [label]
        for n in names:
            ds = R["datasets"][n]
            row.append(cell(get(ds, g, ["deployed", "false_alarm_rate"])))
            row.append(cell(get(ds, g, ["deployed", "recall_injected"])))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("\n### Wilcoxon signed-rank tests (two-sided, paired AUROCs)\n")
    lines.append("| Comparison | pairs | p | median difference | first higher | second higher | ties |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, w in R["wilcoxon"].items():
        a, b = k.split("_vs_")
        lines.append(f"| {a} vs {b} | {w['pairs']} | {w['p_value']:.4f} | "
                     f"{w['median_difference_real_minus_control']:+.4f} | {w['real_higher_in']} | "
                     f"{w['control_higher_in']} | {w['ties']} |")
    out = ROOT / "test_runs/flybrain/part7_tables.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
