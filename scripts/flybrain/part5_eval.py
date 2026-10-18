"""Part 5: fair evaluation on the TEST slices, with the settings chosen in Part 4.

    python scripts/flybrain/part5_eval.py
Per dataset (time split from fbdata): 150 baseline readings fit every method;
150 validation normal readings give each method's deployed threshold (their
99th percentile); the test slice is scored once: its normal readings, its real
labelled events (grapevine) and the injected anomalies (60 per type, one fixed
set used by every method). Where scoring the whole test slice would take over 4
hours (part4_timing.json), a fixed stratified sample of 300 normal test readings
is used.

Methods, all on the same readings:
 a. real MaleCNS graph, mapping A (seeds 0-4) and mapping B, at their Part 4 settings
 b. random graph with the same neuron and connection counts, seeds 0-4
 c. real graph with connection targets shuffled (every neuron keeps its number of
    links), seeds 0-4
 d. z-score baseline (largest per-channel z) and IsolationForest (100 trees, seed 0)
The controls use the mapping that won on validation (Part 4), with its settings;
control seed s is paired with mapping-A seed s when that mapping is A.

Metrics: AUROC, AUPRC, recall at 1 % false alarms (threshold = 99th percentile of
the test normal scores), overall and per anomaly type; plus the deployed view
(validation threshold): recall and false-alarm rate. Wilcoxon signed-rank test
(two-sided) of the real graph against each control over paired AUROCs (dataset x
anomaly type or real events x seed).
Seeds: baseline sample 0, validation 1, test sample 2, test injection 12,
IsolationForest 0, graphs 0-4, Poisson 999.
Writes test_runs/flybrain/part5_results.json, scores_<dataset>_{test,validation}.csv
and figures/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fbdata  # noqa: E402
import fbeval  # noqa: E402

OUT = fbdata.ROOT / "test_runs/flybrain"
FIG = OUT / "figures"
N_BASE, N_VAL, N_TEST_SAMPLE, TEST_PER_TYPE = 150, 150, 300, 60
SEED_BASE, SEED_VAL, SEED_TEST, SEED_INJECT = 0, 1, 2, 12
GRAPH_SEEDS = (0, 1, 2, 3, 4)
PAUSE_BETWEEN_CONTROLS_S = 120


def better_mapping(choice) -> str:
    return "A" if choice["real_mapping_A"]["validation_auroc_mean"] >= \
        choice["real_mapping_B"]["validation_auroc_mean"] else "B"


def _metrics_vs(nrm, an):
    from sklearn.metrics import average_precision_score

    y = np.r_[np.zeros(len(nrm)), np.ones(len(an))]
    s = np.r_[nrm, an]
    thr = np.percentile(nrm, 99)
    return {"auroc": round(fbeval.auroc(nrm, an), 4), "auprc": round(float(average_precision_score(y, s)), 4),
            "recall_at_1pct_fa": round(float((an > thr).mean()), 4)}


def metrics(test_scores, val_scores, labels):
    labels = np.asarray(labels)
    nrm = test_scores[labels == "normal"]
    inj = np.isin(labels, fbdata.ANOMALY_TYPES)
    m = {"injected": _metrics_vs(nrm, test_scores[inj]),
         "by_type": {k: _metrics_vs(nrm, test_scores[labels == k])
                     for k in fbdata.ANOMALY_TYPES if (labels == k).any()}}
    thr = float(np.percentile(val_scores, 99))
    m["deployed"] = {"threshold_validation_p99": thr,
                     "false_alarm_rate": round(float((nrm > thr).mean()), 4),
                     "recall_injected": round(float((test_scores[inj] > thr).mean()), 4)}
    if (labels == "event").any():
        m["real_events"] = _metrics_vs(nrm, test_scores[labels == "event"])
        m["deployed"]["recall_real_events"] = round(float((test_scores[labels == "event"] > thr).mean()), 4)
    return m


def graph_scores(kind, mapping, ch, base, val, test, s, tag):
    ck = (s["steps"],)
    B = fbeval.simulate(kind, mapping, ch, base, s["rate_scale"], f"{tag}_base", ck)[0]
    V = fbeval.simulate(kind, mapping, ch, val, s["rate_scale"], f"{tag}_val", ck)[0]
    T = fbeval.simulate(kind, mapping, ch, test, s["rate_scale"], f"{tag}_test", ck)[0]
    ro = None
    if s["readout"] == "two_step":
        ro = fbeval.two_step(kind, np.unique(np.concatenate([np.asarray(mapping[c]) for c in ch])))
    return fbeval.score(B, T, ro, s["steps"], s["score"]), fbeval.score(B, V, ro, s["steps"], s["score"])


def classic_scores(Xb, Xv, Xt):
    from sklearn.ensemble import IsolationForest

    iso = IsolationForest(n_estimators=100, random_state=0).fit(Xb)
    mu, sd = Xb.mean(0), Xb.std(0)
    return {"zscore": (np.abs((Xt - mu) / sd).max(1), np.abs((Xv - mu) / sd).max(1)),
            "isolation_forest": (-iso.score_samples(Xt), -iso.score_samples(Xv))}


GROUPS = {"real_A": "real MaleCNS, mapping A", "real_B": "real MaleCNS, mapping B",
          "random": "random graph", "shuffled": "shuffled real graph",
          "zscore": "z-score", "isolation_forest": "IsolationForest"}


def group_of(method):
    for g in ("real_A", "real_B", "random", "shuffled"):
        if method.startswith(g):
            return g
    return method


def paired_units(ds_results, method):
    """AUROC per (dataset, anomaly type or real events) for one method."""
    out = {}
    for name, ds in ds_results.items():
        m = ds["methods"][method]
        for k, v in m["by_type"].items():
            out[(name, k)] = v["auroc"]
        if "real_events" in m:
            out[(name, "real_events")] = m["real_events"]["auroc"]
    return out


def wilcoxon(ds_results, real_of_seed, control_prefix):
    from scipy.stats import wilcoxon as wx

    a, b = [], []
    for s in GRAPH_SEEDS:
        r = paired_units(ds_results, real_of_seed(s))
        c = paired_units(ds_results, f"{control_prefix}{s}")
        for k in r:
            a.append(r[k])
            b.append(c[k])
    a, b = np.array(a), np.array(b)
    st = wx(a, b, alternative="two-sided")
    return {"pairs": int(len(a)), "statistic": float(st.statistic), "p_value": float(st.pvalue),
            "median_difference_real_minus_control": round(float(np.median(a - b)), 4),
            "real_higher_in": int((a > b).sum()), "control_higher_in": int((a < b).sum()), "ties": int((a == b).sum())}


def figures(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    FIG.mkdir(parents=True, exist_ok=True)
    names = list(results["datasets"])
    groups = list(GROUPS)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        ds = results["datasets"][name]
        for i, g in enumerate(groups):
            vals = [m["injected"]["auroc"] for k, m in ds["methods"].items() if group_of(k) == g]
            ax.bar(i, np.mean(vals), color="#4a6fa5" if g.startswith("real") else "#9aa5b1")
            ax.scatter([i] * len(vals), vals, color="black", s=10, zorder=3)
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(len(groups)), [GROUPS[g] for g in groups], rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{name}: AUROC, injected anomalies")
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG / "auroc_by_method.png", dpi=130)
    plt.close(fig)
    for name in names:
        df = pd.read_csv(OUT / f"scores_{name}_test.csv")
        inj = df.label.isin(fbdata.ANOMALY_TYPES)
        sub = df[(df.label == "normal") | inj]
        y = sub.label != "normal"
        fig, ax = plt.subplots(figsize=(5, 5))
        for col in ["real_A0", "real_B", "random0", "shuffled0", "zscore", "isolation_forest"]:
            if col in sub:
                fpr, tpr, _ = roc_curve(y, sub[col])
                ax.plot(fpr, tpr, label=col)
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        ax.set_xlabel("false alarm rate")
        ax.set_ylabel("recall")
        ax.set_title(f"{name}: ROC, injected anomalies (seed 0)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"roc_{name}.png", dpi=130)
        plt.close(fig)


def keep_awake():
    """Ask Windows not to idle-sleep while this runs (an idle laptop slowed and then slept
    through an earlier run, test_runs/flybrain/part5_engine_fix_check.json). Closing the lid
    can still sleep it."""
    if sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    keep_awake()
    choice = json.loads((OUT / "part4_choice.json").read_text(encoding="utf-8"))
    timing = json.loads((OUT / "part4_timing.json").read_text(encoding="utf-8"))
    real_maps = json.loads((OUT / "part3_mapping.json").read_text(encoding="utf-8"))["mappings"]
    win = better_mapping(choice)
    win_setting = choice[f"real_mapping_{win}"]
    results = {"settings": {"real_mapping_A": choice["real_mapping_A"], "real_mapping_B": choice["real_mapping_B"]},
               "controls_use_mapping": win, "datasets": {}}
    # ERA5-Land sites (sugarcane region) join when downloaded; settings are NOT tuned on them.
    for name, loader in {**fbdata.LOADERS, **fbdata.era5_available()}.items():
        t0 = time.time()
        df, _ = loader()
        ch = fbdata.channels_of(df)
        sp = fbdata.split(df)
        norm = fbdata.norm_from(sp["baseline"], ch)
        bl = sp["baseline"][sp["baseline"].event == 0].reset_index(drop=True)
        vl = sp["validation"][sp["validation"].event == 0].reset_index(drop=True)
        test = sp["test"]
        if name in timing["full_test_estimates"]:
            use_sample = timing["full_test_estimates"][name]["use_sample"]
        else:   # same 4-hour rule, from the per-reading GPU time measured in Part 4
            n_full = len(test) + (4 if "soil_moisture" in ch else 3) * TEST_PER_TYPE
            hours = n_full * timing["seconds_per_reading_all_16_graph_runs"] / 3600
            use_sample = hours > timing["limit_hours"]
            results.setdefault("full_test_estimates_added", {})[name] = {
                "readings": n_full, "estimated_hours_all_16_graph_runs": round(hours, 2), "use_sample": use_sample}
        tn = test[test.event == 0].reset_index(drop=True)
        if use_sample:
            tn = tn.iloc[fbdata.stratified(len(tn), N_TEST_SAMPLE, SEED_TEST)]
        te = test[test.event == 1]
        anoms = fbdata.inject(test, ch, norm, TEST_PER_TYPE, fbdata.EVENT_WINDOW[name], SEED_INJECT)
        row = lambda r: {c: float(r[c]) for c in ch}  # noqa: E731
        braw = [row(r) for _, r in bl.iloc[fbdata.stratified(len(bl), N_BASE, SEED_BASE)].iterrows()]
        vraw = [row(r) for _, r in vl.iloc[fbdata.stratified(len(vl), N_VAL, SEED_VAL)].iterrows()]
        traw = ([row(r) for _, r in tn.iterrows()] + [row(r) for _, r in te.iterrows()]
                + [{c: a[c] for c in ch} for a in anoms])
        base, val, tst = [norm(r) for r in braw], [norm(r) for r in vraw], [norm(r) for r in traw]
        labels = ["normal"] * len(tn) + ["event"] * len(te) + [a["kind"] for a in anoms]
        ds = {"channels": list(ch),
              "sizes": {"baseline": len(base), "validation_normal": len(val), "test_normal": len(tn),
                        "test_normal_is_sample": use_sample,
                        "test_normal_available": int((test.event == 0).sum()), "test_real_events": len(te),
                        "test_injected": {k: labels.count(k) for k in fbdata.ANOMALY_TYPES},
                        "injections_value_unchanged": {k: sum(1 for a in anoms if a["kind"] == k and a["unchanged"])
                                                       for k in fbdata.ANOMALY_TYPES}},
              "methods": {}}
        sc = {}
        for m in real_maps:
            s = choice["real_mapping_B" if m == "B" else "real_mapping_A"]
            sc[f"real_{m}"] = graph_scores("real", real_maps[m], ch, base, val, tst, s, f"p5_{name}_real_{m}")
            print(name, f"real_{m}", f"{time.time() - t0:.0f}s", flush=True)
        for ctl in ("random", "shuffled"):
            for s in GRAPH_SEEDS:
                mp = real_maps["B" if win == "B" else f"A{s}"]
                n_sims = len(fbeval.TIMING)
                sc[f"{ctl}{s}"] = graph_scores(f"{ctl}{s}", mp, ch, base, val, tst, win_setting,
                                               f"p5_{name}_{ctl}{s}")
                print(name, f"{ctl}{s}", f"{time.time() - t0:.0f}s", flush=True)
                if len(fbeval.TIMING) > n_sims:
                    time.sleep(PAUSE_BETWEEN_CONTROLS_S)    # let the laptop GPU cool; cached runs skip it
        X = lambda rs: np.array([[r[c] for c in ch] for r in rs])  # noqa: E731
        sc.update(classic_scores(X(base), X(val), X(tst)))
        for k, (st, sv) in sc.items():
            ds["methods"][k] = metrics(np.asarray(st), np.asarray(sv), labels)
        pd.DataFrame({"label": labels, **{c: [r[c] for r in traw] for c in ch},
                      **{k: v[0] for k, v in sc.items()}}).to_csv(OUT / f"scores_{name}_test.csv", index_label="i")
        pd.DataFrame({**{c: [r[c] for r in vraw] for c in ch},
                      **{k: v[1] for k, v in sc.items()}}).to_csv(OUT / f"scores_{name}_validation.csv",
                                                                   index_label="i")
        ds["summary"] = {}
        for g in GROUPS:
            ks = [k for k in ds["methods"] if group_of(k) == g]
            entry = {"runs": len(ks)}
            for metric in ("auroc", "auprc", "recall_at_1pct_fa"):
                v = np.array([ds["methods"][k]["injected"][metric] for k in ks])
                entry[metric] = {"mean": round(float(v.mean()), 4),
                                 "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
                                 "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
            for t in list(ds["methods"][ks[0]]["by_type"]) + (["real_events"] if len(te) else []):
                v = np.array([(ds["methods"][k]["real_events"] if t == "real_events"
                               else ds["methods"][k]["by_type"][t])["auroc"] for k in ks])
                entry[f"auroc_{t}"] = {"mean": round(float(v.mean()), 4),
                                       "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None}
            ds["summary"][g] = entry
        ds["seconds"] = round(time.time() - t0, 1)
        results["datasets"][name] = ds
        (OUT / "part5_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    real = (lambda s: "real_B") if win == "B" else (lambda s: f"real_A{s}")
    results["wilcoxon"] = {
        f"real_{win}_vs_random": wilcoxon(results["datasets"], real, "random"),
        f"real_{win}_vs_shuffled": wilcoxon(results["datasets"], real, "shuffled"),
        "real_B_vs_real_A": wilcoxon(results["datasets"], lambda s: "real_B", "real_A"),
    }
    results["simulation_timing"] = [{"graph": g, "readings": n, "steps": s, "seconds": round(t, 1)}
                                    for g, n, s, t in fbeval.TIMING]
    (OUT / "part5_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    figures(results)
    for name, ds in results["datasets"].items():
        print("==", name, ds["sizes"])
        for g, e in ds["summary"].items():
            print(f"  {g:18s} AUROC {e['auroc']['mean']:.3f} sd {e['auroc']['sd']} AUPRC {e['auprc']['mean']:.3f}"
                  f" R@1%FA {e['recall_at_1pct_fa']['mean']:.3f}")
    print(json.dumps(results["wilcoxon"], indent=1))


if __name__ == "__main__":
    main()
