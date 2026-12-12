"""Compile report evidence and aligned qualitative examples from recorded runs."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inspection.data import decode, resize_rgb

RESULTS = Path("results")
REPORT = Path("docs/report_materials")
DATA_ROOT = Path("data/mvtec")


def panel(category, identifiers, filename):
    directory = RESULTS/category
    predictions = pd.read_csv(directory/"baseline_test.csv")
    manifest = pd.read_csv(directory/"manifest.csv").set_index("sample_id")
    with np.load(directory/"baseline_test_maps.npz") as base, np.load(directory/"patchcore_test_maps.npz") as patch:
        assert np.array_equal(base["ids"], patch["ids"])
        size = base["maps"].shape[-1]
        fig, axes = plt.subplots(len(identifiers), 4, figsize=(9, 2.3*len(identifiers)), squeeze=False)
        base_maps, patch_maps, masks = base["maps"], patch["maps"], base["masks"]
        for axis, identifier in zip(axes, identifiers, strict=True):
            index = predictions.index[predictions.sample_id==identifier][0]
            rgb = resize_rgb(decode(DATA_ROOT/identifier), size)
            for ax, image, title in zip(axis, (rgb, masks[index], base_maps[index], patch_maps[index]),
                                        ("Input", "Ground truth", "Template", "PatchCore"), strict=True):
                ax.imshow(image, cmap="gray" if title=="Ground truth" else "inferno")
                ax.set_title(title)
                ax.axis("off")
            axis[0].set_title(f"{manifest.loc[identifier, 'defect']} / {Path(identifier).stem}")
        fig.tight_layout()
        fig.savefig(RESULTS/"figures"/filename, dpi=160)
        plt.close(fig)


def economic_figures():
    scores = pd.read_csv(RESULTS/"thresholds.csv")
    policies = pd.read_csv(RESULTS/"policies.csv")
    tests = policies[policies.split=="test"].copy()
    benchmark = tests[tests.policy=="economic"].pivot(index="category", columns="model", values="expected_cost")
    tests["baseline_economic_cost"] = tests.category.map(benchmark.baseline)
    tests["savings_per_product"] = tests.baseline_economic_cost-tests.expected_cost
    tests["percent_cost_reduction"] = 100*tests.savings_per_product/tests.baseline_economic_cost.replace(0,np.nan)
    tests.to_csv(REPORT/"production_policy_comparison.csv", index=False)
    scenarios = pd.read_csv(RESULTS/"sensitivity.csv")
    for category, group in scores.groupby("category"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (model, frame) in zip(axes[0], group.groupby("model"), strict=True):
            cut = tests.query("category == @category and model == @model and policy == 'economic'").threshold.iloc[0]
            finite = frame[np.isfinite(frame.threshold)]
            ax.plot(finite.threshold, finite.expected_cost)
            if np.isfinite(cut):
                ax.axvline(cut, color="crimson", linestyle="--", label="Selected")
                ax.legend()
            else:
                ax.text(.05,.9,"Accept all selected",transform=ax.transAxes)
            ax.set(xlabel=f"{model.title()} raw threshold", ylabel="Validation cost ($/unit)")
        measured = tests.query("category == @category and policy in ['economic','f1','accept_all','reject_all']")
        measured.pivot(index="policy",columns="model",values="expected_cost").plot.bar(ax=axes[1,0], rot=20)
        axes[1,0].set(ylabel="Held-out projected cost ($/unit)", xlabel="Policy")
        for model, frame in group.groupby("model"):
            axes[1,1].plot(frame.fpr, frame.fnr, label=model)
        axes[1,1].legend()
        axes[1,1].set(xlabel="Validation FPR", ylabel="Validation FNR")
        fig.tight_layout()
        fig.savefig(RESULTS/"figures"/f"{category}_economics.png", dpi=160)
        plt.close(fig)

        match = scenarios.query("category == @category and fp_cost == 10")
        pivot = match[match.policy=="recalibrated"].pivot(index=["p","fn_cost"],columns="model",
                                                           values="expected_cost")
        heatmap = (pivot.baseline-pivot.patchcore).unstack()
        fig, axes = plt.subplots(2,2,figsize=(11,8))
        heat = axes[0,0].imshow(heatmap, aspect="auto", cmap="RdBu", origin="lower")
        axes[0,0].set(xticks=range(len(heatmap.columns)), xticklabels=heatmap.columns,
                      yticks=range(len(heatmap.index)), yticklabels=[f"{p:.1%}" for p in heatmap.index],
                      xlabel="Escape cost ($)",ylabel="Defect prevalence",title="PatchCore savings ($/unit)")
        fig.colorbar(heat,ax=axes[0,0])
        for (model,policy), frame in match.groupby(["model","policy"]):
            label = f"{model} / {policy}"
            p_slice = frame[frame.fn_cost==200].sort_values("p")
            fn_slice = frame[frame.p==.02].sort_values("fn_cost")
            axes[0,1].plot(p_slice.p*100,p_slice.expected_cost, label=label)
            axes[1,0].plot(fn_slice.fn_cost,fn_slice.expected_cost, label=label)
            if policy=="recalibrated":
                axes[1,1].plot(p_slice.p*100,p_slice.threshold.replace(np.inf,np.nan), label=model)
        for ax, xlabel in zip((axes[0,1],axes[1,0],axes[1,1]),
                              ("Defect prevalence (%)","Escape cost ($)","Defect prevalence (%)"),strict=True):
            ax.set(xlabel=xlabel,ylabel="Raw threshold" if ax is axes[1,1] else "Projected cost ($/unit)")
            ax.legend(fontsize=7)
        axes[1,1].set_title("Accept-all thresholds omitted")
        fig.tight_layout()
        fig.savefig(RESULTS/"figures"/f"{category}_sensitivity.png", dpi=160)
        plt.close(fig)
    benchmark.plot.bar(rot=0,ylabel="Projected cost per product ($)",xlabel="Category")
    plt.tight_layout()
    plt.savefig(RESULTS/"figures"/"default_economic_comparison.png",dpi=160)
    plt.close()

def computational_figures():
    runtime = pd.read_csv(RESULTS/"runtime.csv")
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    runtime.pivot(index="category",columns="model",values="median_ms").plot.bar(ax=axes[0],rot=0)
    runtime.assign(artifact_mib=runtime.artifact_bytes/(1024**2)).pivot(
        index="category",columns="model",values="artifact_mib").plot.bar(ax=axes[1],rot=0)
    axes[0].set(xlabel="",ylabel="Median decode-to-map latency (ms)")
    axes[1].set(xlabel="",ylabel="Fitted artifact size (MiB)",title="CNN backbone excluded")
    fig.tight_layout()
    fig.savefig(RESULTS/"figures"/"latency_and_artifacts.png",dpi=160)
    plt.close(fig)


def confusion_figures(metrics):
    fig, axes = plt.subplots(3,2,figsize=(7,9))
    for ax, row in zip(axes.ravel(), metrics.sort_values(["category","model"]).itertuples(),strict=True):
        matrix = np.array([[row.tn,row.fp],[row.fn,row.tp]], dtype=int)
        ax.imshow(matrix,cmap="Blues")
        for (r,c), value in np.ndenumerate(matrix):
            ax.text(c,r,str(value),ha="center",va="center",color="white" if value>matrix.max()/2 else "black")
        ax.set(xticks=[0,1],xticklabels=["Accept","Reject"],yticks=[0,1],yticklabels=["Normal","Defective"],
               title=f"{row.category.replace('_',' ').title()} / {row.model}")
    fig.tight_layout()
    fig.savefig(RESULTS/"figures"/"economic_confusion_matrices.png",dpi=160)
    plt.close(fig)

def main(include_image_evidence=False):
    REPORT.mkdir(exist_ok=True)
    economic_figures()
    if not (RESULTS/"resources/inference_benchmarks.csv").exists():
        computational_figures()
    policy = pd.read_csv(RESULTS/"policies.csv")
    images = pd.read_csv(RESULTS/"image.csv")
    pixels = pd.read_csv(RESULTS/"pixel.csv")
    metrics = (policy.query("split == 'test' and policy == 'economic'")
               .merge(images.query("split == 'test'"), on=["category","model","split"])
               .merge(pixels.query("split == 'test'"), on=["category","model","split"]))
    exact_path = RESULTS/"review/exact_binomial_intervals.csv"
    if exact_path.exists():
        exact = pd.read_csv(exact_path).query("policy == 'economic'")
        for name in ("FPR","FNR"):
            bounds = exact[exact.rate==name][["category","model","lower","upper"]].rename(
                columns={"lower":f"{name.lower()}_exact95_lower","upper":f"{name.lower()}_exact95_upper"})
            metrics = metrics.merge(bounds,on=["category","model"],validate="one_to_one")
    metrics.to_csv(REPORT/"test_economic_benchmark.csv", index=False)
    if len(metrics)==6:
        confusion_figures(metrics)
    summaries = []
    failures = pd.read_csv(RESULTS/"failures.csv")
    for category, frame in metrics.groupby("category"):
        scores = frame.set_index("model")
        base, patch = scores.loc["baseline"], scores.loc["patchcore"]
        summaries.append(f"- {category.replace('_',' ').title()}: template / PatchCore AUROC "
                         f"{base.auroc:.3f} / {patch.auroc:.3f}, projected cost per product "
                         f"${base.expected_cost:.3f} / ${patch.expected_cost:.3f}, "
                         f"false rejects {int(base.fp)} / {int(patch.fp)} and escapes {int(base.fn)} / {int(patch.fn)}.")
        if include_image_evidence:
            folder = RESULTS/category
            predictions = pd.read_csv(folder/"baseline_test.csv")
            representatives = predictions.groupby("defect", sort=True).first().sample_id.tolist()
            panel(category, representatives, f"{category}_examples.png")
            errors = failures[failures.category==category]
            if len(errors):
                selected = errors.groupby(["model","label"]).first().sample_id.drop_duplicates().tolist()
                panel(category, selected, f"{category}_failures.png")
            with np.load(folder/"template.npz") as template:
                fig, axes = plt.subplots(1, 2, figsize=(7,3))
                for ax, key in zip(axes, ("mean", "std"), strict=True):
                    array = template[key]
                    ax.imshow(array if key=="mean" and array.shape[-1]==3 else array.mean(-1), cmap="gray")
                    ax.set(title=key.capitalize())
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(RESULTS/"figures"/f"{category}_template.png", dpi=160)
                plt.close(fig)
    (REPORT/"master_results.md").write_text("# Held-out benchmark\n\n"
        "Default scenario assumes 2% production defects and hypothetical costs in USD.\n\n"
        +"\n".join(summaries)+"\n\nThe comparisons use thresholds selected separately on validation scores. "
        "See the paired confidence intervals before interpreting differences as stable estimates.\n")
    if exact_path.exists():
        with (REPORT/"master_results.md").open("a") as report:
            report.write("\n## Final review\n\n"
                         "The main score and selected threshold results are unchanged. The unconditional "
                         "reject-all comparator now projects $9.90 per product in all categories.\n\n"
                         "For default PatchCore FPR, the 95% exact upper endpoints are 26.46% for Bottle "
                         "(0/12), 24.71% for Metal Nut (0/13), and 17.65% for Leather (0/19). "
                         "See [the exact intervals](exact_error_intervals.md) and [deployment feasibility](deployment_feasibility.md) "
                         "for the new uncertainty and resource evidence. The paired bootstrap is retained.\n")
    manifest = pd.read_csv(RESULTS/"data/split_manifest.csv")
    manifest.groupby(["category","split","defect","height","width"]).size().rename("count").to_csv(
        REPORT/"dataset_statistics.csv")
    manifest[manifest.label==1][["category","defect","sample_id","defect_pixel_fraction"]].to_csv(
        REPORT/"defect_sizes.csv", index=False)
    pd.DataFrame({"figure":[str(p) for p in sorted((RESULTS/"figures").glob("*.png"))],
                  "topic":[p.stem.replace("_"," ") for p in sorted((RESULTS/"figures").glob("*.png"))]
                  }).to_csv(REPORT/"figure_catalog.csv", index=False)
    trials = pd.read_csv(RESULTS/"spc_trials.csv")
    trials.assign(detected=trials.delay_batches.notna()).groupby(["category","model","scenario"]).agg(
        stable_false_alarms=("false_alarms","sum"), stable_batches=("stable_batches","sum"),
        detection_fraction=("detected","mean"), median_delay_when_detected=("delay_batches","median")
    ).to_csv(REPORT/"spc_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--include-image-evidence", action="store_true")
    args = parser.parse_args()
    RESULTS, REPORT, DATA_ROOT = args.results, args.report, args.data_root
    main(args.include_image_evidence)
