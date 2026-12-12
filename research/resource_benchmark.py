"""Measure existing fitted models in a fresh Linux process per category and device."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import yaml

from inspection.data import decode, resize_rgb
from inspection.template import Template

WARMUP = 5
REPETITIONS = 2
THREADS = 4


def rss():
    fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    return {name: int(fields[name].split()[0])*1024 for name in ("VmRSS", "VmHWM")}


def reset_rss_high_water():
    Path("/proc/self/clear_refs").write_text("5")


def tensor_storage(groups):
    """Count each backing storage once, including shared/view tensors."""
    seen = set()
    output = {}
    for group, tensors in groups.items():
        size = 0
        for tensor in tensors:
            storage = tensor.untyped_storage()
            identity = (tensor.device, storage.data_ptr())
            if identity not in seen:
                size += storage.nbytes()
                seen.add(identity)
        output[group] = size
    return output


def model_storage(model, path, config):
    if isinstance(model, Template):
        # Three loaded Python floats, expressed as the numeric payload only.
        arrays = model.mean.nbytes + model.std.nbytes
        return dict(neural_parameters=0, trainable_parameters=0, backbone_parameter_bytes=0,
                    backbone_buffer_bytes=0, bank_bytes=0, other_state_bytes=24, template_array_bytes=arrays,
                    persistent_bytes=arrays+24, checkpoint_bytes=0, category_artifact_bytes=path.stat().st_size,
                    total_artifact_bytes=path.stat().st_size, parameter_dtypes=str(model.mean.dtype),
                    buffer_dtype_counts={}, bank_dtype=None)
    net = model.model
    feature = net.feature_extractor
    parameters = list(feature.parameters())
    buffers = list(feature.buffers())
    known = {id(t) for t in parameters + buffers + [net.memory_bank]}
    other = [t for t in net.state_dict(keep_vars=True).values() if id(t) not in known]
    groups = dict(backbone_parameter_bytes=parameters, backbone_buffer_bytes=buffers,
                  bank_bytes=[net.memory_bank], other_state_bytes=other+[model.mean, model.std])
    sizes = tensor_storage(groups)
    from huggingface_hub import try_to_load_from_cache

    checkpoint = try_to_load_from_cache("timm/wide_resnet50_2.racm_in1k", "model.safetensors",
                                        revision="30f73aceaaa1911830a9795b83ab1908dba18719")
    if not isinstance(checkpoint, str):
        raise FileNotFoundError("The documented pretrained checkpoint is missing from the Hugging Face cache")
    checkpoint_bytes = Path(checkpoint).stat().st_size
    return dict(**sizes, neural_parameters=sum(t.numel() for t in parameters),
                trainable_parameters=sum(t.numel() for t in parameters if t.requires_grad),
                backbone=config["backbone"], persistent_bytes=sum(sizes.values()), template_array_bytes=0,
                checkpoint_bytes=checkpoint_bytes, category_artifact_bytes=path.stat().st_size,
                total_artifact_bytes=checkpoint_bytes+path.stat().st_size,
                parameter_dtypes=", ".join(sorted({str(t.dtype) for t in parameters})),
                buffer_dtype_counts=dict(Counter(str(t.dtype) for t in buffers)),
                bank_shape=list(net.memory_bank.shape), bank_dtype=str(net.memory_bank.dtype),
                embedding_dimensions=net.memory_bank.shape[1])


def run(category, name, device, output):
    torch_threads = torch_interop_threads = None
    if name == "patchcore":
        import torch
        from inspection.models import PatchCore

        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        torch_threads = torch.get_num_threads()
        torch_interop_threads = torch.get_num_interop_threads()
    cv2.setNumThreads(THREADS)
    config = yaml.safe_load(Path("inspection/ui/config.yml").read_text())
    size = config["image_size"]
    results = Path("results")/category
    prediction = pd.read_csv(results/f"{name}_test.csv")
    root = Path("data/mvtec")
    gpu = device == "cuda"
    sync = torch.cuda.synchronize if gpu else lambda: None

    idle = rss()["VmRSS"]
    reset_rss_high_water()
    start = perf_counter()
    if name == "baseline":
        path = results/"template.npz"
        model = Template.load(path)
    else:
        path = results/"memory_bank.pt"
        model = PatchCore(config, device).load(path)
    sync()
    load_ms = 1000*(perf_counter()-start)
    loaded = rss()
    gpu_loaded = torch.cuda.memory_allocated() if gpu else None
    storage = model_storage(model, path, config)

    def inspect(sample):
        start = perf_counter()
        rgb = resize_rgb(decode(root/sample), size)
        sync()
        model_start = perf_counter()
        score, anomaly = model(rgb)
        sync()
        stop = perf_counter()
        return score, (stop-model_start)*1000, (stop-start)*1000

    for sample in prediction.sample_id.iloc[:WARMUP]:
        inspect(sample)
    sync()
    reset_rss_high_water()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for rep in range(REPETITIONS):
        for sample in prediction.sample_id:
            score, model_ms, end_ms = inspect(sample)
            rows.append(dict(sample_id=sample, repetition=rep, score=score,
                             model_ms=model_ms, end_to_end_ms=end_ms))
    inference = rss()
    peak_allocated = torch.cuda.max_memory_allocated() if gpu else None
    peak_reserved = torch.cuda.max_memory_reserved() if gpu else None
    frame = pd.DataFrame(rows)
    stats = dict(category=category, model=name, device=device, initialization_ms=load_ms,
                 idle_rss_bytes=idle, loaded_rss_bytes=loaded["VmRSS"], load_peak_rss_bytes=loaded["VmHWM"],
                 inference_peak_rss_bytes=inference["VmHWM"], incremental_peak_rss_bytes=inference["VmHWM"]-idle,
                 incremental_loaded_rss_bytes=loaded["VmRSS"]-idle,
                 peak_cuda_allocated_bytes=peak_allocated, peak_cuda_reserved_bytes=peak_reserved,
                 loaded_cuda_allocated_bytes=gpu_loaded, median_ms=frame.end_to_end_ms.median(),
                 mean_ms=frame.end_to_end_ms.mean(), p95_ms=frame.end_to_end_ms.quantile(.95),
                 model_median_ms=frame.model_ms.median(), model_mean_ms=frame.model_ms.mean(),
                 model_p95_ms=frame.model_ms.quantile(.95), throughput_per_s=1000/frame.end_to_end_ms.mean(),
                 samples=len(prediction), repetitions=REPETITIONS, warmup=WARMUP, batch_size=1, image_size=size,
                 torch_threads=torch_threads, torch_interop_threads=torch_interop_threads,
                 opencv_threads=cv2.getNumThreads(), **storage)
    output.mkdir(parents=True, exist_ok=True)
    key = f"{category}_{name}_{device}"
    frame.to_csv(output/f"{key}.csv", index=False)
    (output/f"{key}.json").write_text(json.dumps(stats, indent=2))
    print(f"{key}: {stats['median_ms']:.2f} ms median, {stats['throughput_per_s']:.1f}/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=("bottle", "metal_nut", "leather"))
    parser.add_argument("model", choices=("baseline", "patchcore"))
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=Path("results/resources/raw"))
    args = parser.parse_args()
    run(args.category, args.model, args.device, args.output)
