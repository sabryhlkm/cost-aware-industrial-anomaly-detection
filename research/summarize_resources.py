"""Aggregate isolated deployment runs and compare CPU/GPU decisions."""
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULT = Path("results")
OUTPUT = RESULT/"resources"
RAW = OUTPUT/"raw"
REPORT = Path("docs/report_materials")
MIB = 1024**2
CATEGORY_ORDER = ["bottle","metal_nut","leather"]
LABELS = {"baseline/cpu":"Classical · CPU","patchcore/cpu":"PatchCore · CPU","patchcore/cuda":"PatchCore · GPU"}
COLORS = ["#ae5719","#136f89","#654795"]


def metadata():
    cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    ram_kib = int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1])
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version",
                                  "--format=csv,noheader"],text=True).strip()
    versions = {p:importlib.metadata.version(p) for p in ["torch","torchvision","opencv-python","timm","anomalib","numpy"]}
    return dict(cpu=cpu, logical_cpus_available=len(os.sched_getaffinity(0)),
                linux_distribution=platform.freedesktop_os_release()["PRETTY_NAME"],
                installed_ram_bytes=1024*ram_kib, gpu_inventory=gpu, python=platform.python_version(),
                framework_versions=versions, gpu_telemetry="PyTorch allocator only; process-level NVML not collected",
                precision="FP32 weights / bank / inputs, int64 counters where used",
                timing="Sequential batch-1 perf_counter wall time. Includes decode, resize, normalization, forward, and returned CPU map for end-to-end. CUDA synchronized before and after the model call.")


def score_agreement():
    rows = []
    policies = pd.read_csv(RESULT/"policies.csv").query("split == 'test' and policy in ['economic','f1']")
    comparisons = [(category, "baseline", "cpu") for category in CATEGORY_ORDER]
    comparisons += [(category,"patchcore","cpu") for category in CATEGORY_ORDER]
    for category,model,device in comparisons:
        table = pd.read_csv(RAW/f"{category}_{model}_{device}.csv").query("repetition == 0")
        old = pd.read_csv(RESULT/category/f"{model}_test.csv")[["sample_id","score"]]
        references = [("original_gpu" if model=="patchcore" else "original_cpu",old)]
        if model=="patchcore" and (RAW/f"{category}_patchcore_cuda.csv").is_file():
            references.append(("review_gpu",pd.read_csv(RAW/f"{category}_patchcore_cuda.csv")
                               .query("repetition == 0")[["sample_id","score"]]))
        for source,reference in references:
            assert set(table.sample_id)==set(reference.sample_id)
            joined = table.merge(reference,on="sample_id",suffixes=("_new","_reference"),validate="one_to_one")
            delta = np.abs(joined.score_new-joined.score_reference)
            for policy in policies.query("category == @category and model == @model").itertuples():
                a, b = joined.score_new >= policy.threshold, joined.score_reference >= policy.threshold
                disagreement = joined.loc[a!=b,"sample_id"].tolist()
                rows.append(dict(category=category,model=model,device=device,reference=source,
                                 policy=policy.policy,threshold=policy.threshold,samples=len(joined),
                                 max_absolute_score_difference=delta.max(),mean_absolute_score_difference=delta.mean(),
                                 decision_disagreements=len(disagreement),disagreement_ids=";".join(disagreement)))
    return pd.DataFrame(rows)


def figures(frame, storage):
    axes_label = [c.replace("_"," ").title() for c in CATEGORY_ORDER]
    storage = storage.set_index("category").loc[CATEGORY_ORDER]
    fig,axes = plt.subplots(1,2,figsize=(12,4),layout="constrained")
    totals = pd.DataFrame({"Classical template":storage.baseline_artifact_bytes/MIB,
                           "PatchCore checkpoint":storage.checkpoint_bytes/MIB,
                           "PatchCore bank":storage.category_artifact_bytes/MIB},index=storage.index)
    totals.index = axes_label
    totals[["Classical template"]].plot.bar(ax=axes[0],rot=0,legend=False,color="#ae5719")
    totals[["PatchCore checkpoint","PatchCore bank"]].plot.bar(stacked=True,ax=axes[1],rot=0,color=["#136f89","#654795"])
    axes[0].set(ylabel="Required disk storage (MiB)",title="Classical")
    axes[1].set(ylabel="Required disk storage (MiB)",title="PatchCore (one category)")
    fig.savefig(RESULT/"figures"/"deployment_storage.png",dpi=180)
    plt.close(fig)
    labels = frame.model+"/"+frame.device
    frame = frame.assign(configuration=labels.map(LABELS))
    configs = [label for label in LABELS.values() if label in set(frame.configuration)]
    fig,axes = plt.subplots(1,2,figsize=(12,4),layout="constrained",sharey=True)
    for ax, column, title in zip(axes,["median_ms","p95_ms"],["Median","95th percentile"],strict=True):
        pivot = frame.pivot(index="category",columns="configuration",values=column).loc[CATEGORY_ORDER,configs]
        pivot.index = axes_label
        pivot.plot.bar(ax=ax,rot=0,color=COLORS,legend=ax is axes[0])
        ax.set(title=title,ylabel="End-to-end latency (ms)")
    fig.savefig(RESULT/"figures"/"deployment_latency.png",dpi=180)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(12,4),layout="constrained")
    ram = frame.pivot(index="category",columns="configuration",values="inference_peak_rss_bytes").loc[CATEGORY_ORDER,configs]/MIB
    ram.index = axes_label
    ram.plot.bar(ax=axes[0],rot=0,color=COLORS)
    axes[0].set(title="Peak process RAM during inference",ylabel="RSS (MiB)")
    if "PatchCore · GPU" in configs:
        gpu = frame[frame.device=="cuda"].set_index("category").loc[CATEGORY_ORDER]
        gpu = gpu[["peak_cuda_allocated_bytes","peak_cuda_reserved_bytes"]]/MIB
        gpu.index = axes_label
        gpu.rename(columns={"peak_cuda_allocated_bytes":"Allocated","peak_cuda_reserved_bytes":"Reserved"}).plot.bar(ax=axes[1],rot=0)
        axes[1].set(title="PyTorch GPU allocator peaks",ylabel="VRAM (MiB)")
    else:
        axes[1].axis("off")
        axes[1].text(.5,.5,"GPU memory measurements pending",ha="center")
    fig.savefig(RESULT/"figures"/"deployment_memory.png",dpi=180)
    plt.close(fig)


def write_feasibility(frame, feasibility, multi):
    lines = ["# Deployment feasibility", "",
             "Measured on the lab AMD Ryzen 9 9950X3D and NVIDIA GeForce RTX 5070 Ti at batch size 1. "
             "Compare these results with the intended inspection cadence and leave headroom for acquisition, queueing and I/O.", "",
             "| Category | Configuration | Median / P95 (ms) | Products/s | Peak process RSS (MiB) | "
             "Peak CUDA allocated / reserved (MiB) | Cadences meeting both criteria (products/s) |",
             "|---|---|---:|---:|---:|---:|---|"]
    for row in frame.sort_values(["category","model","device"]).itertuples():
        case = feasibility[(feasibility.category==row.category)&(feasibility.model==row.model)&
                           (feasibility.device==row.device)]
        passed = case[case.mean_throughput_meets_target & case.p95_fits_product_interval].target_products_per_s
        rate = ", ".join(str(v) for v in passed) or "None"
        gpu = (f"{row.peak_cuda_allocated_bytes/MIB:.1f} / {row.peak_cuda_reserved_bytes/MIB:.1f}"
               if row.device=="cuda" else "CPU")
        lines.append(f"| {row.category.replace('_',' ').title()} | {LABELS[row.model+'/'+row.device]} | "
                     f"{row.median_ms:.2f} / {row.p95_ms:.2f} | {row.throughput_per_s:.1f} | "
                     f"{row.inference_peak_rss_bytes/MIB:.1f} | {gpu} | {rate} |")
    lines.extend(["","A cadence passes when the measured mean throughput meets the target and P95 latency fits within "
                  "one product interval. This is an illustrative comparison without a queueing or deadline guarantee.","",
                  "The standalone classical CPU process avoids the deep learning stack. PatchCore CPU is "
                  "technically feasible on this tested workstation at 1 and 10 products/s under the measured "
                  "conditions. At 30 products/s, the tested PatchCore CPU cases are undersized, so use measured "
                  "accelerated capacity or test another deployment design before committing to that cadence.","",
                  f"The full checkpoint occupies {multi['shared_disk_checkpoint_bytes']/MIB:.2f} MiB on disk. "
                  f"With all three banks, PatchCore requires {multi['all_patchcore_deployment_disk_bytes']/MIB:.2f} MiB of "
                  f"model files. Three separate retained instances hold {multi['retained_model_instances_persistent_bytes']/MIB:.2f} "
                  "MiB of persistent model tensors before runtime overhead.","",
                  "The original illustrative ROI scenarios use hypothetical inspection and deployment costs. "
                  "Treat these measurements as capacity and resource inputs, never as estimates of hardware purchase price, "
                  "energy cost, or exact minimum system requirements."])
    (REPORT/"deployment_feasibility.md").write_text("\n".join(lines)+"\n")

def summarize():
    frame = pd.DataFrame(json.loads(p.read_text()) for p in sorted(RAW.glob("*.json")))
    cpu = frame.query("device == 'cpu'")
    storage_columns = ["category","model","backbone","neural_parameters","trainable_parameters","template_array_bytes",
                       "backbone_parameter_bytes","backbone_buffer_bytes","embedding_dimensions","bank_shape","bank_dtype",
                       "bank_bytes","other_state_bytes","persistent_bytes","checkpoint_bytes","category_artifact_bytes",
                       "total_artifact_bytes","parameter_dtypes","buffer_dtype_counts"]
    storage = cpu[storage_columns].copy()
    storage.to_csv(OUTPUT/"model_storage.csv",index=False)
    patch = storage.query("model == 'patchcore'").merge(storage.query("model == 'baseline'")[["category","category_artifact_bytes"]]
             .rename(columns={"category_artifact_bytes":"baseline_artifact_bytes"}), on="category",validate="one_to_one")
    assert patch.checkpoint_bytes.nunique()==1
    multi = dict(categories=len(patch), shared_disk_checkpoint_bytes=int(patch.checkpoint_bytes.iloc[0]),
                 all_patchcore_category_artifacts_bytes=int(patch.category_artifact_bytes.sum()),
                 all_patchcore_deployment_disk_bytes=int(patch.checkpoint_bytes.iloc[0]+patch.category_artifact_bytes.sum()),
                 retained_model_instances_persistent_bytes=int(patch.persistent_bytes.sum()),
                 all_classical_disk_bytes=int(patch.baseline_artifact_bytes.sum()),
                 all_classical_persistent_bytes=int(storage.query("model == 'baseline'").persistent_bytes.sum()))
    (OUTPUT/"multi_category_storage.json").write_text(json.dumps(multi,indent=2)+"\n")
    (OUTPUT/"environment.json").write_text(json.dumps(metadata(),indent=2)+"\n")
    frame.drop(columns=[c for c in storage_columns if c not in ("category","model")]).to_csv(OUTPUT/"inference_benchmarks.csv",index=False)
    score_agreement().to_csv(OUTPUT/"score_decision_agreement.csv",index=False)
    fields = ["category","model","device","neural_parameters","backbone_parameter_bytes","backbone_buffer_bytes",
              "bank_bytes","persistent_bytes","total_artifact_bytes","inference_peak_rss_bytes",
              "peak_cuda_allocated_bytes","peak_cuda_reserved_bytes","median_ms","p95_ms","throughput_per_s"]
    report = frame[fields].copy()
    for col in report.select_dtypes(include="number").columns:
        if col.endswith("_bytes"):
            report[col.replace("_bytes","_mib")] = report[col]/MIB
    report.to_csv(REPORT/"computational_comparison.csv",index=False,float_format="%.6f")
    feasibility = []
    for row in frame.itertuples(index=False):
        for cadence in (1,10,30,60):
            budget = 1000/cadence
            feasibility.append(dict(category=row.category,model=row.model,device=row.device,
                                    target_products_per_s=cadence,budget_ms=budget,
                                    mean_throughput_meets_target=row.throughput_per_s>=cadence,
                                    p95_fits_product_interval=row.p95_ms<=budget,
                                    mean_throughput_products_per_s=row.throughput_per_s,p95_ms=row.p95_ms))
    cadence = pd.DataFrame(feasibility)
    cadence.to_csv(OUTPUT/"cadence_feasibility.csv",index=False)
    write_feasibility(frame,cadence,multi)
    figures(frame,patch)


if __name__=="__main__":
    summarize()
