"""Evaluate saved scores and maps without fitting models or tuning on test."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from inspection.evaluation import localization
from inspection.spc import simulated_spc
from inspection.ui import CONFIG_PATH
from inspection.economics import choose, evaluate, expected_cost, sweep


def confidence_intervals(frames, thresholds, cost):
    rng = np.random.default_rng(42)
    y = frames["baseline"].label.to_numpy()
    scores = {name: frame.score.to_numpy() for name, frame in frames.items()}
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rows = []
    for _ in range(500):
        idx = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        row = {}
        for name, score in scores.items():
            result = evaluate(y[idx], score[idx] >= thresholds[name], cost)
            for metric in ("fpr", "fnr", "expected_cost"):
                row[f"{name}_{metric}"] = result[metric]
            row[f"{name}_auroc"] = roc_auc_score(y[idx], score[idx])
        row["cost_difference_baseline_minus_patchcore"] = row["baseline_expected_cost"] - row["patchcore_expected_cost"]
        rows.append(row)
    intervals = pd.DataFrame(rows).quantile([.025, .975]).T
    intervals.columns = ["lower", "upper"]
    return intervals.rename_axis("metric").reset_index()


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze(output, cost):
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    tables = {key: [] for key in ("policies", "pixel", "image", "thresholds", "sensitivity", "intervals",
                                  "spc", "spc_trials", "defects", "failures", "runtime", "fit", "deployment")}
    for category in ("bottle", "metal_nut", "leather"):
        directory = output/category
        if not (directory/"runtime.csv").exists():
            continue
        manifest = pd.read_csv(directory/"manifest.csv")
        manifest.groupby(["split", "defect"]).size().unstack(fill_value=0).plot.bar(stacked=True)
        plt.ylabel("Images")
        save_figure(plt.gcf(), figures/f"{category}_composition.png")
        fig, ax = plt.subplots()
        ax.hist(manifest.loc[manifest.label==1, "defect_pixel_fraction"]*100, bins=15)
        ax.set(xlabel="Defective pixels (%)", ylabel="Defective images")
        save_figure(fig, figures/f"{category}_defect_sizes.png")

        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        frames, thresholds = {}, {}
        for model in ("baseline", "patchcore"):
            val = pd.read_csv(directory/f"{model}_validation.csv")
            test = pd.read_csv(directory/f"{model}_test.csv")
            frames[model] = test
            curve = sweep(val.label, val.score, cost)
            tables["thresholds"].extend(curve.assign(category=category, model=model).to_dict("records"))
            metadata = dict(category=category, model=model)
            for frame in (val, test):
                split = frame.split.iloc[0]
                tables["image"].append(dict(**metadata, split=split, count=len(frame),
                                            auroc=roc_auc_score(frame.label, frame.score),
                                            ap=average_precision_score(frame.label, frame.score)))
                tables["pixel"].append(dict(**metadata, split=split,
                                             **localization(directory/f"{model}_{split}_maps.npz")))
            for policy in ("f1", "youden", "economic", "accept_all", "reject_all"):
                selected = (curve.iloc[-1] if policy=="accept_all" else curve.iloc[0] if policy=="reject_all"
                            else choose(curve, policy))
                for frame in (val, test):
                    split = frame.split.iloc[0]
                    threshold = selected.threshold
                    result = evaluate(frame.label, frame.score>=threshold, cost)
                    tables["policies"].append(dict(**metadata, split=split, policy=policy,
                                                  threshold=threshold, **result))
                    if split=="test" and policy=="economic":
                        thresholds[model] = threshold
                        rows, summaries = simulated_spc(category, model, dict(**result, val_fpr=selected.fpr,
                                                                              val_fnr=selected.fnr), cost)
                        tables["spc"].extend(rows)
                        tables["spc_trials"].extend(summaries)
                        predictions = frame.assign(rejected=frame.score>=threshold, threshold=threshold)
                        for defect, group in predictions.groupby("defect"):
                            tables["defects"].append(dict(**metadata, defect=defect, count=len(group),
                                                          rejected=group.rejected.sum()))
                        tables["failures"].extend(predictions[predictions.label!=predictions.rejected]
                                                 .to_dict("records"))
            for p in (.001, .005, .01, .02, .05, .1):
                for fn in (20, 50, 100, 200, 500, 1000):
                    for fp in (2, 10, 20):
                        scenario = dict(cost, p=p, fn=fn, fp=fp)
                        reweighted = curve.assign(expected_cost=expected_cost(curve.fpr, curve.fnr, scenario))
                        selected = choose(reweighted, "economic")
                        for policy, threshold in [("recalibrated", selected.threshold),
                                                  ("fixed_default", thresholds[model])]:
                            result = evaluate(test.label, test.score>=threshold, scenario)
                            tables["sensitivity"].append(dict(**metadata, p=p, fn_cost=fn, fp_cost=fp,
                                                              threshold=threshold, policy=policy, **result))
            fpr, tpr, _ = roc_curve(test.label, test.score)
            precision, recall, _ = precision_recall_curve(test.label, test.score)
            axes[0,0].plot(fpr, tpr, label=model)
            axes[0,1].plot(recall, precision, label=model)
            finite = curve[np.isfinite(curve.threshold)]
            axes[1,0].plot(np.arange(len(curve))/(len(curve)-1), curve.expected_cost, label=model)
            for label in (0,1):
                ranked = np.searchsorted(np.sort(val.score), test.loc[test.label==label, "score"])/len(val)
                axes[1,1].hist(ranked, bins=np.linspace(0,1,11), histtype="step", label=f"{model}, label {label}")
            tables["fit"].append(dict(**metadata, **__import__("json").loads((directory/f"{model}_fit.json").read_text())))
        for ax, labels in zip(axes.ravel(), [("False-positive rate", "True-positive rate"), ("Recall", "Precision"),
                                              ("Fraction of thresholds traversed", "Validation cost per product ($)"),
                                              ("Score rank relative to validation", "Test images")], strict=True):
            ax.set(xlabel=labels[0], ylabel=labels[1])
            ax.legend(fontsize=8)
        fig.suptitle(category.replace("_", " ").title())
        save_figure(fig, figures/f"{category}_benchmark.png")
        if not frames["baseline"].sample_id.equals(frames["patchcore"].sample_id):
            raise ValueError("Models must be evaluated on identical samples in the same order")
        tables["intervals"].extend(confidence_intervals(frames, thresholds, cost).assign(category=category)
                                   .to_dict("records"))
        tables["runtime"].extend(pd.read_csv(directory/"runtime.csv").assign(category=category).to_dict("records"))
        policy_rows = [r for r in tables["policies"] if r["category"]==category and r["split"]=="test" and r["policy"]=="economic"]
        savings = policy_rows[0]["expected_cost"]-policy_rows[1]["expected_cost"]
        for volume in (10000, 100000, 1000000):
            for fixed in (1000, 5000, 20000):
                for variable in (0, .01, .05):
                    margin = savings-variable
                    tables["deployment"].append(dict(category=category, units=volume, fixed_cost=fixed,
                          incremental_cost_per_unit=variable, gross_saving_per_unit=savings,
                          net_saving=volume*margin-fixed, break_even_units=np.ceil(fixed/margin) if margin>0 else np.nan))

    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output/f"{name}.csv", index=False)
    if tables["spc"]:
        spc = pd.DataFrame(tables["spc"])
        for category, group in spc.groupby("category"):
            fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(12, 5))
            for ax, ((model, scenario), frame) in zip(axes.ravel(), group.groupby(["model", "scenario"]), strict=True):
                ax.plot(frame.batch, frame.reject_fraction, linewidth=1)
                ax.axhline(frame.ucl.iloc[0], color="crimson")
                ax.axhline(frame.lcl.iloc[0], color="crimson")
                ax.axhline(frame.center.iloc[0], color="gray", linestyle="--")
                alarms = frame[frame.alarm]
                ax.scatter(alarms.batch, alarms.reject_fraction, color="crimson", s=10, zorder=3)
                if scenario != "stable":
                    ax.axvline(20, color="gray", linestyle=":")
                ax.set(title=f"{model} / {scenario}", xlabel="Batch", ylabel="Reject fraction")
            fig.suptitle("Simulated p-charts")
            save_figure(fig, figures/f"{category}_spc.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    analyze(args.output, yaml.safe_load(args.config.read_text())["cost"])
