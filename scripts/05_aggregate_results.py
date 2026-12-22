"""Step 5: collect all runs into tables, confusion matrices, classification reports and figures.

    python scripts/05_aggregate_results.py

Outputs (in outputs/):
    tables/results_long.csv            one row per run x lighting condition (test set)
    tables/summary_<metric>.csv        mean and SD over seeds
    tables/drop_from_clean.csv         change relative to the clean test images
    tables/per_class_metrics.csv       precision / recall / F1 per class (mean over seeds)
    tables/model_comparison_P0.csv     custom CNN vs transfer learning under P0
    tables/*.md                        the same tables in Markdown for the README
    reports/classification_report_*.txt   per model, pipeline and condition (all seeds pooled)
    figures/...                        bar charts, heatmaps, confusion matrices
"""
import _common  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from steeldefect import config as C
from steeldefect.evaluation import compute_metrics, report_text
from steeldefect.plotting import (
    plot_confusion_grid,
    plot_confusion_matrix,
    plot_heatmap,
    plot_metric_by_condition,
    plot_model_comparison,
)


def load_runs(out: Path, train_illumination: bool = False):
    rows, per_class, preds = [], [], []
    for mfile in sorted((out / "runs").glob("*/metrics.json")):
        r = json.loads(mfile.read_text())
        if bool(r.get("train_illumination", False)) != train_illumination:
            continue
        for cond, m in r["metrics"]["test"].items():
            rows.append({"model": r["model"], "pipeline": r["pipeline"], "seed": r["seed"], "condition": cond,
                         "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
                         "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"]})
            for cls, v in m["per_class"].items():
                per_class.append({"model": r["model"], "pipeline": r["pipeline"], "seed": r["seed"],
                                  "condition": cond, "class": cls, **{k: v[k] for k in ("precision", "recall", "f1")}})
        p = pd.read_csv(mfile.parent / "test_predictions.csv")
        p["model"], p["pipeline"], p["seed"] = r["model"], r["pipeline"], r["seed"]
        preds.append(p)
    if not rows:
        raise SystemExit("No finished runs found in outputs/runs. Run scripts/04_train_evaluate.py first.")
    return pd.DataFrame(rows), pd.DataFrame(per_class), pd.concat(preds, ignore_index=True)


def mean_sd(long: pd.DataFrame, metric: str) -> pd.DataFrame:
    g = long.groupby(["model", "pipeline", "condition"])[metric]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    out.columns = ["model", "pipeline", "condition", f"{metric}_mean", f"{metric}_std", "n_seeds"]
    return out


def pretty_table(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Rows = model + pipeline, columns = conditions, cells = 'mean ± sd' (just the value for one seed)."""
    s = summary.copy()
    s["cell"] = s.apply(
        lambda r: f"{r[f'{metric}_mean']:.3f}" if r["n_seeds"] < 2
        else f"{r[f'{metric}_mean']:.3f} ± {r[f'{metric}_std']:.3f}", axis=1)
    t = s.pivot_table(index=["model", "pipeline"], columns="condition", values="cell", aggfunc="first")
    t = t.reindex(columns=C.CONDITIONS)
    order = [(m, p) for m in C.MODELS for p in C.PIPELINES if (m, p) in t.index]
    return t.loc[order]


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
        df["model"] = df["model"].map(lambda m: C.MODEL_LABELS.get(m, m))
        df["pipeline"] = df["pipeline"].map(lambda p: C.PIPELINE_LABELS.get(p, p))
        df = df.rename(columns={"model": "Model", "pipeline": "Preprocessing"})
        return df.to_markdown(floatfmt=floatfmt, index=False)
    return df.to_markdown(floatfmt=floatfmt) if hasattr(df, "to_markdown") else df.to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(C.OUTPUT_DIR))
    ap.add_argument("--train-illumination", action="store_true", help="aggregate Experiment D runs instead")
    args = ap.parse_args()
    out = Path(args.out_dir)
    tag = "_trainlight" if args.train_illumination else ""
    tables, figs, reports = out / "tables", out / "figures", out / "reports"
    for d in (tables, figs, reports):
        d.mkdir(parents=True, exist_ok=True)

    long, per_class, preds = load_runs(out, args.train_illumination)
    long.to_csv(tables / f"results_long{tag}.csv", index=False)

    # ---- summary tables (mean ± SD over seeds) --------------------------------------
    sums = {m: mean_sd(long, m) for m in ("accuracy", "macro_f1", "macro_precision", "macro_recall")}
    for m, s in sums.items():
        s.to_csv(tables / f"summary_{m}{tag}.csv", index=False)
        (tables / f"summary_{m}{tag}.md").write_text(to_markdown(pretty_table(s, m)))

    # ---- drop from clean --------------------------------------------------------------
    f1 = sums["macro_f1"]
    clean = f1[f1.condition == "clean"].set_index(["model", "pipeline"])["macro_f1_mean"]
    drop = f1.copy()
    drop["drop_vs_clean"] = drop.apply(lambda r: clean[(r["model"], r["pipeline"])] - r["macro_f1_mean"], axis=1)
    drop.to_csv(tables / f"drop_from_clean{tag}.csv", index=False)
    drop_wide = drop.pivot_table(index=["model", "pipeline"], columns="condition", values="drop_vs_clean")
    drop_wide = drop_wide.reindex(columns=[c for c in C.CONDITIONS if c != "clean"])
    (tables / f"drop_from_clean{tag}.md").write_text(to_markdown(drop_wide))

    # ---- per-class metrics ------------------------------------------------------------
    pc = per_class.groupby(["model", "pipeline", "condition", "class"])[["precision", "recall", "f1"]].mean().reset_index()
    pc.to_csv(tables / f"per_class_metrics{tag}.csv", index=False)

    # ---- model comparison under P0 (Experiment E) -------------------------------------
    cmp_ = sums["macro_f1"][sums["macro_f1"].pipeline == "P0"].merge(
        sums["accuracy"][sums["accuracy"].pipeline == "P0"], on=["model", "pipeline", "condition", "n_seeds"])
    cmp_.to_csv(tables / f"model_comparison_P0{tag}.csv", index=False)

    # ---- figures ----------------------------------------------------------------------
    for model in long["model"].unique():
        plot_metric_by_condition(sums["macro_f1"], model, "macro_f1", figs / f"macro_f1_by_condition_{model}{tag}.png")
        plot_metric_by_condition(sums["accuracy"], model, "accuracy", figs / f"accuracy_by_condition_{model}{tag}.png")
        d = drop[drop.model == model].pivot_table(index="pipeline", columns="condition", values="drop_vs_clean")
        d = d.reindex(index=[p for p in C.PIPELINES if p in d.index], columns=[c for c in C.CONDITIONS if c != "clean"])
        plot_heatmap(d, f"{C.MODEL_LABELS[model]}: macro F1 lost versus clean images", figs / f"f1_drop_heatmap_{model}{tag}.png",
                     fmt="{:.2f}", vmin=0, xlabel="Lighting condition", ylabel="Pipeline")
    if "P0" in long["pipeline"].unique() and long[long.pipeline == "P0"]["model"].nunique() > 1:
        plot_model_comparison(sums["macro_f1"], "P0", "macro_f1", figs / f"model_comparison_macro_f1_P0{tag}.png")
        plot_model_comparison(sums["accuracy"], "P0", "accuracy", figs / f"model_comparison_accuracy_P0{tag}.png")

    # ---- confusion matrices and classification reports (seeds pooled) -----------------
    for model in preds["model"].unique():
        cms = {}
        for pipe in preds[preds.model == model]["pipeline"].unique():
            for cond in C.CONDITIONS:
                d = preds[(preds.model == model) & (preds.pipeline == pipe) & (preds.condition == cond)]
                m = compute_metrics(d["y_true"], d["y_pred"])
                cms[(pipe, cond)] = np.array(m["confusion_matrix"])
                (reports / f"classification_report_{model}_{pipe}_{cond}{tag}.txt").write_text(
                    f"{C.MODEL_LABELS[model]} | {C.PIPELINE_LABELS[pipe]} | {cond}\n"
                    f"(test set, predictions of {d['seed'].nunique()} seed{'s' if d['seed'].nunique() != 1 else ''} pooled)\n\n" + report_text(d["y_true"], d["y_pred"]))
            plot_confusion_matrix(cms[(pipe, "clean")], f"{model} | {pipe} | clean test images",
                                  figs / "confusion" / f"confusion_{model}_{pipe}_clean{tag}.png")
            plot_confusion_matrix(cms[(pipe, "glare_strong")], f"{model} | {pipe} | strong glare",
                                  figs / "confusion" / f"confusion_{model}_{pipe}_glare_strong{tag}.png")
        plot_confusion_grid(cms, f"Confusion matrices ({C.MODEL_LABELS[model]}, seeds pooled): rows = pipeline, columns = lighting condition",
                            figs / f"confusion_grid_{model}{tag}.png")

    # per-class recall heatmaps (RQ3)
    for (model, pipe), d in pc.groupby(["model", "pipeline"]):
        t = d.pivot_table(index="class", columns="condition", values="recall").reindex(index=C.CLASS_NAMES, columns=C.CONDITIONS)
        plot_heatmap(t, f"Per-class recall: {model}, {pipe}", figs / "per_class" / f"recall_{model}_{pipe}{tag}.png",
                     fmt="{:.2f}", vmin=0, vmax=1, xlabel="Lighting condition", ylabel="Defect class")

    print(f"Aggregated {long[['model','pipeline','seed']].drop_duplicates().shape[0]} runs.")
    print("\nMacro F1 (test, mean ± SD over seeds):")
    print(pretty_table(sums["macro_f1"], "macro_f1").to_string())
    print(f"\nTables -> {tables}\nFigures -> {figs}\nReports -> {reports}")


if __name__ == "__main__":
    main()
