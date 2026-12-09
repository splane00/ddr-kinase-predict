#!/usr/bin/env python3
"""
Evaluation metrics for ABMIL runs (used by 05_train.py; also runs standalone to re-score a run).

  python3 06_metrics.py --run abmil_runs/pathways [--n-boot 2000]

Reads <run>/config.json, re-pools every <run>/fold_*/test_predictions.csv (so folds that finished after
05_train.py wrote cv_predictions.csv are included; falls back to cv_predictions.csv) and writes:
  cv_metrics.csv           per fold x target (as during training)
  cv_metrics_pooled.csv    all out-of-fold predictions pooled: value, bootstrap 95% CI, p-value, BH q-value
  cv_metrics_by_type.csv   pooled metrics within each cancer type (with CIs)
  cv_per_class.csv         classification: precision / recall / F1 / AUC / support per class
  cv_confusion.csv         classification: confusion matrix (rows = true, columns = predicted)
  cv_calibration.csv       classification: reliability bins (confidence vs accuracy)

Regression metrics   spearman (+p), pearson (+p), r2, mae, rmse, within_type_spearman (+p),
                     baseline_type_mean_{spearman,r2,mae}, delta_spearman_vs_baseline, delta_r2_vs_baseline
Classification       accuracy, balanced_accuracy, macro_f1, weighted_f1, macro_auc, weighted_auc,
                     brier, log_loss, ece (expected calibration error, 15 bins)
CIs are percentile bootstraps over patients; p-values for correlations use the t approximation
(within-type: df reduced by the number of cancer types); q-values are Benjamini-Hochberg across targets.
Caveat: pooled out-of-fold predictions are not independent and CV pushes null correlations slightly
negative (each training mean excludes the test patients), so p-values are approximate. Trust a result
when the per-fold correlations agree in sign and the bootstrap CI clearly excludes 0 on the positive side.
No scipy / sklearn needed.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- basic statistics

def _mask(*arrs):
    m = np.ones(len(arrs[0]), bool)
    for x in arrs:
        m &= ~np.isnan(np.asarray(x, float))
    return m


def _rank(x):
    return pd.Series(x).rank().to_numpy()


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = _mask(a, b)
    if m.sum() < 3 or a[m].std() == 0 or b[m].std() == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = _mask(a, b)
    return pearson(_rank(a[m]), _rank(b[m])) if m.sum() >= 3 else np.nan


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = _mask(y, p)
    ss = ((y[m] - y[m].mean()) ** 2).sum()
    return float(1 - ((y[m] - p[m]) ** 2).sum() / ss) if m.sum() >= 3 and ss > 0 else np.nan


def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = _mask(y, p)
    return float(np.abs(y[m] - p[m]).mean()) if m.any() else np.nan


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = _mask(y, p)
    return float(np.sqrt(((y[m] - p[m]) ** 2).mean())) if m.any() else np.nan


def centre_within(y, p, groups, min_n=3):
    """Truth and prediction centred within each group; groups with < min_n members dropped."""
    df = pd.DataFrame({"y": y, "p": p, "g": groups}).dropna()
    df = df[df.groupby("g")["y"].transform("size") >= min_n]
    yc = df["y"] - df.groupby("g")["y"].transform("mean")
    pc = df["p"] - df.groupby("g")["p"].transform("mean")
    return yc.to_numpy(), pc.to_numpy(), df["g"].nunique()


def within_group_spearman(y, p, groups):
    yc, pc, _ = centre_within(y, p, groups)
    return spearman(yc, pc) if len(yc) >= 3 else np.nan


# ---------------------------------------------------------------- p-values (t approximation)

def _betacf(a, b, x, itmax=300, eps=3e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    return h


def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def corr_pvalue(r, n, n_covariates=0):
    """Two-sided p for a correlation coefficient (t test, df = n - 2 - covariates)."""
    df = n - 2 - n_covariates
    if np.isnan(r) or df < 1:
        return np.nan
    if abs(r) >= 1:
        return 0.0
    t2 = r * r * df / (1 - r * r)
    return float(betainc(df / 2, 0.5, df / (df + t2)))


def bh_fdr(p):
    """Benjamini-Hochberg q-values (NaNs kept)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


# ---------------------------------------------------------------- task metrics

def regression_metrics(y, p, base=None, groups=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = _mask(y, p)
    out = dict(n=int(m.sum()), spearman=spearman(y, p), pearson=pearson(y, p), r2=r2(y, p),
               mae=mae(y, p), rmse=rmse(y, p))
    out["spearman_p"] = corr_pvalue(out["spearman"], out["n"])
    out["pearson_p"] = corr_pvalue(out["pearson"], out["n"])
    if groups is not None:
        yc, pc, g = centre_within(y, p, groups)
        out["within_type_spearman"] = spearman(yc, pc) if len(yc) >= 3 else np.nan
        out["within_type_spearman_p"] = corr_pvalue(out["within_type_spearman"], len(yc), max(g - 1, 0))
    if base is not None:
        base = np.asarray(base, float)
        out["baseline_type_mean_spearman"] = spearman(y, base)
        out["baseline_type_mean_r2"] = r2(y, base)
        out["baseline_type_mean_mae"] = mae(y, base)
        out["delta_spearman_vs_baseline"] = out["spearman"] - out["baseline_type_mean_spearman"]
        out["delta_r2_vs_baseline"] = out["r2"] - out["baseline_type_mean_r2"]
    return out


def auc_binary(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = _rank(np.concatenate([pos, neg]))
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibration_bins(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append(dict(bin_low=lo, bin_high=hi, n=int(m.sum()),
                             mean_confidence=float(conf[m].mean()), accuracy=float(correct[m].mean())))
    return pd.DataFrame(rows)


def per_class_table(y, prob, classes):
    pred = prob.argmax(1)
    rows = []
    for c, name in enumerate(classes):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec + rec) else 0.0
        rows.append(dict(cls=name, support=int((y == c).sum()), precision=prec, recall=rec, f1=f1,
                         auc=auc_binary((y == c).astype(int), prob[:, c])))
    return pd.DataFrame(rows)


def classification_metrics(y, prob, classes, n_bins=15):
    y, prob = np.asarray(y), np.asarray(prob, float)
    pred = prob.argmax(1)
    pc = per_class_table(y, prob, classes)
    present = pc[pc["support"] > 0]
    w = present["support"] / present["support"].sum()
    onehot = np.eye(len(classes))[y]
    conf = prob.max(1)
    correct = (pred == y).astype(float)
    bins = calibration_bins(conf, correct, n_bins)
    ece = float((bins["n"] * (bins["mean_confidence"] - bins["accuracy"]).abs()).sum() / len(y)) if len(bins) else np.nan
    return dict(n=len(y), accuracy=float(correct.mean()),
                balanced_accuracy=float(present["recall"].mean()),
                macro_f1=float(present["f1"].mean()), weighted_f1=float((present["f1"] * w).sum()),
                macro_auc=float(present["auc"].mean(skipna=True)),
                weighted_auc=float((present["auc"].fillna(0) * w).sum()),
                brier=float(((prob - onehot) ** 2).sum(1).mean()),
                log_loss=float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1)).mean()),
                ece=ece)


# ---------------------------------------------------------------- bootstrap

def bootstrap_ci(fn, n, n_boot=1000, seed=0, alpha=0.05):
    """fn(idx) -> dict of metrics; returns {metric: (low, high)} from patient resampling."""
    if n_boot <= 0 or n < 3:
        return {}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        try:
            draws.append(fn(rng.integers(0, n, n)))
        except (ValueError, ZeroDivisionError, IndexError):
            continue
    if not draws:
        return {}
    d = pd.DataFrame(draws)
    return {c: (float(d[c].quantile(alpha / 2)), float(d[c].quantile(1 - alpha / 2)))
            for c in d.columns if pd.api.types.is_numeric_dtype(d[c])}


# ---------------------------------------------------------------- run-level evaluation

def fold_metrics(preds, task, targets=None, classes=None, label="label"):
    """Metrics for one prediction frame (one fold, or the validation set during training)."""
    rows = []
    if task == "regression":
        for c in targets:
            base = preds[f"base_{c}"] if f"base_{c}" in preds else None
            rows.append(dict(target=c, **regression_metrics(preds[f"true_{c}"], preds[f"pred_{c}"],
                                                            base, preds["TumorType"].to_numpy())))
    else:
        y, prob = _class_arrays(preds, classes)
        rows.append(dict(target=label, **classification_metrics(y, prob, classes)))
    return pd.DataFrame(rows)


def _class_arrays(preds, classes):
    cidx = {c: i for i, c in enumerate(classes)}
    return preds["true"].astype(str).map(cidx).to_numpy(), preds[[f"prob_{c}" for c in classes]].to_numpy(float)


POINT_ONLY = {"n", "spearman_p", "pearson_p", "within_type_spearman_p"}


def _with_ci(point, ci):
    row = {}
    for k, v in point.items():
        row[k] = v
        if k in ci and k not in POINT_ONLY:
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = ci[k]
    return row


def evaluate_run(preds, task, targets=None, classes=None, label="label", n_boot=1000, seed=0,
                 min_type_n=10):
    """All evaluation tables for a set of out-of-fold predictions."""
    preds = preds.reset_index(drop=True)
    out = {"per_fold": pd.concat([fold_metrics(p, task, targets, classes, label).assign(fold=k)
                                  for k, p in preds.groupby("fold")], ignore_index=True)}
    groups = preds["TumorType"].to_numpy()
    pooled, by_type = [], []
    if task == "regression":
        for c in targets:
            y, p = preds[f"true_{c}"].to_numpy(float), preds[f"pred_{c}"].to_numpy(float)
            b = preds[f"base_{c}"].to_numpy(float) if f"base_{c}" in preds else None
            pt = regression_metrics(y, p, b, groups)
            ci = bootstrap_ci(lambda i: regression_metrics(y[i], p[i], None if b is None else b[i], groups[i]),
                              len(y), n_boot, seed)
            pooled.append(dict(target=c, **_with_ci(pt, ci)))
            for t in sorted(set(groups)):
                m = (groups == t) & ~np.isnan(y)
                if m.sum() < min_type_n:
                    continue
                yt, ptt = y[m], p[m]
                tm = regression_metrics(yt, ptt)
                tci = bootstrap_ci(lambda i: regression_metrics(yt[i], ptt[i]), len(yt), n_boot, seed)
                by_type.append(dict(target=c, TumorType=t, **_with_ci(tm, tci)))
        pooled = pd.DataFrame(pooled)
        for col in ("spearman_p", "pearson_p", "within_type_spearman_p"):
            if col in pooled:
                pooled[col.replace("_p", "_q")] = bh_fdr(pooled[col])
        by_type = pd.DataFrame(by_type)
        if len(by_type):
            by_type["spearman_q"] = bh_fdr(by_type["spearman_p"])     # across all target x type tests
    else:
        y, prob = _class_arrays(preds, classes)
        pt = classification_metrics(y, prob, classes)
        ci = bootstrap_ci(lambda i: classification_metrics(y[i], prob[i], classes), len(y), n_boot, seed)
        pooled = pd.DataFrame([dict(target=label, **_with_ci(pt, ci))])
        out["per_class"] = per_class_table(y, prob, classes)
        pred = prob.argmax(1)
        out["confusion"] = pd.crosstab(pd.Categorical([classes[i] for i in y], classes),
                                       pd.Categorical([classes[i] for i in pred], classes),
                                       rownames=["true"], colnames=["pred"], dropna=False)
        out["calibration"] = calibration_bins(prob.max(1), (pred == y).astype(float))
        for t in sorted(set(groups)):          # e.g. accuracy within each cancer type when label != TumorType
            m = groups == t
            if m.sum() >= min_type_n:
                by_type.append(dict(target=label, TumorType=t, n=int(m.sum()),
                                    accuracy=float((pred[m] == y[m]).mean())))
        by_type = pd.DataFrame(by_type)
    out["pooled"], out["by_type"] = pooled, by_type
    return out


def write_tables(tables, outdir):
    outdir = Path(outdir)
    names = {"per_fold": "cv_metrics.csv", "pooled": "cv_metrics_pooled.csv", "by_type": "cv_metrics_by_type.csv",
             "per_class": "cv_per_class.csv", "confusion": "cv_confusion.csv", "calibration": "cv_calibration.csv"}
    for k, fname in names.items():
        if k in tables and tables[k] is not None and len(tables[k]):
            tables[k].to_csv(outdir / fname, index=k == "confusion")


def summary_lines(tables, task):
    lines = []
    per_fold, pooled = tables["per_fold"], tables["pooled"]
    skip = {"fold", "target", "n"}
    lines.append("Per-fold mean +/- sd")
    for t, g in per_fold.groupby("target"):
        lines.append(f"  {t}  (n per fold ~{int(g['n'].mean())})")
        for c in [c for c in per_fold.columns if c not in skip and not c.endswith("_p")]:
            lines.append(f"    {c:<32}{g[c].mean():8.3f} +/- {g[c].std():.3f}")
    lines.append("")
    lines.append("Pooled out-of-fold  value [95% bootstrap CI]  (p, BH q)")
    main = ["spearman", "within_type_spearman", "pearson", "r2", "mae", "rmse",
            "baseline_type_mean_spearman", "delta_spearman_vs_baseline", "delta_r2_vs_baseline"] \
        if task == "regression" else \
        ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_auc", "weighted_auc",
         "brier", "log_loss", "ece"]
    for _, r in pooled.iterrows():
        lines.append(f"  {r['target']}  (n = {int(r['n'])})")
        for c in main:
            if c not in r or pd.isna(r[c]):
                continue
            s = f"    {c:<32}{r[c]:8.3f}"
            if f"{c}_ci_low" in r and not pd.isna(r[f"{c}_ci_low"]):
                s += f"  [{r[f'{c}_ci_low']:.3f}, {r[f'{c}_ci_high']:.3f}]"
            if f"{c}_p" in r and not pd.isna(r[f"{c}_p"]):
                s += f"  p={r[f'{c}_p']:.2g} q={r[f'{c}_q']:.2g}"
            lines.append(s)
    bt = tables.get("by_type")
    if task == "regression" and bt is not None and len(bt):
        lines.append("")
        lines.append("Within cancer type (pooled; types with >= 10 patients), spearman [95% CI], BH q")
        for t, g in bt.groupby("target"):
            lines.append(f"  {t}")
            for _, r in g.sort_values("spearman", ascending=False).iterrows():
                ci = f"[{r['spearman_ci_low']:.2f}, {r['spearman_ci_high']:.2f}]" if "spearman_ci_low" in r \
                    and not pd.isna(r["spearman_ci_low"]) else ""
                lines.append(f"    {r['TumorType']:<8} n={int(r['n']):<5} {r['spearman']:6.3f} {ci:<16} "
                             f"q={r['spearman_q']:.2g}")
    if task == "regression":
        lines += ["", "Read delta_spearman_vs_baseline (CI above 0 = beats cancer-type identity) and",
                  "within_type_spearman (signal beyond tissue type) before the raw spearman.",
                  "p/q values are approximate: pooled CV predictions are not independent and null targets",
                  "drift negative under CV. Only a positive CI with consistent per-fold signs counts as signal."]
    return lines


def pool_predictions(run, bag_level="patient", task="regression", classes=None, folds=None):
    """Concatenate <run>/fold_*/test_predictions.csv (out-of-fold predictions). With bag_level 'slide'
    a patient's slide predictions are averaged. Returns (predictions indexed by bag_id, folds pooled)."""
    run = Path(run)
    parts, done = [], []
    for d in sorted(run.glob("fold_*"), key=lambda d: int(d.name.split("_")[1])):
        k = int(d.name.split("_")[1])
        f = d / "test_predictions.csv"
        if f.exists() and (folds is None or k in folds):
            parts.append(pd.read_csv(f, index_col=0))
            done.append(k)
    if not parts:
        raise SystemExit(f"no fold_*/test_predictions.csv under {run}")
    preds = pd.concat(parts)
    if bag_level == "slide":
        num = [c for c in preds.columns if c.startswith(("pred_", "prob_", "true_", "base_"))]
        agg = {c: "mean" for c in num} | {c: "first" for c in ("TumorType", "fold", "true") if c in preds}
        preds = preds.groupby("patient").agg(agg)
        preds.index.name = "bag_id"
        preds.insert(0, "patient", preds.index)
        if task == "classification":
            preds["pred"] = [classes[i] for i in preds[[f"prob_{c}" for c in classes]].to_numpy().argmax(1)]
    return preds, done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="05_train.py output directory")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", help="write tables here instead of into --run")
    a = p.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    out = Path(a.outdir) if a.outdir else run
    out.mkdir(parents=True, exist_ok=True)
    if any(run.glob("fold_*/test_predictions.csv")):
        preds, done = pool_predictions(run, cfg.get("bag_level", "patient"), cfg["task"], cfg.get("classes"))
        print(f"pooled out-of-fold predictions from folds {done}")
        preds.to_csv(out / "cv_predictions.csv")
    else:
        preds = pd.read_csv(run / "cv_predictions.csv")
    tables = evaluate_run(preds, cfg["task"], cfg.get("targets"), cfg.get("classes"), cfg.get("label", "label"),
                          a.n_boot, a.seed)
    write_tables(tables, out)
    txt = "\n".join(summary_lines(tables, cfg["task"]))
    print(txt)
    (out / "metrics_summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
