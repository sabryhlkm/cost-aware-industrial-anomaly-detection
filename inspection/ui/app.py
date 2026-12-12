"""Streamlit inspection and economic decision demonstration."""
import os
from pathlib import Path
from time import perf_counter

from filelock import Timeout
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml

from inspection.data import decode, discover_categories, resize_rgb
from inspection.economics import choose, evaluate, sweep
from inspection.models import PatchCore, Template
from inspection.preparation import compatible_folder, complete, file_inventory, prepare_category, validate_category

from inspection.ui import CONFIG_PATH

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/"results"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())


@st.cache_resource
def load_models(folder, device):
    return {"baseline": Template.load(folder/"template.npz"),
            "patchcore": PatchCore(CONFIG, device).load(folder/"memory_bank.pt")}


st.set_page_config(page_title="Industrial Quality Inspector", layout="wide")
st.title("Industrial Quality Inspector")
dataset = Path(os.environ.get("GROUP16_DATASET", ROOT/"Dataset"))
cache = Path(os.environ.get("GROUP16_PREPARED", ROOT/".runtime/prepared"))
device = os.environ.get("GROUP16_DEVICE", "cpu")
torch.set_num_threads(4)
cv2.setNumThreads(4)
if os.environ.get("GROUP16_DEVICE_WARNING"):
    st.warning(os.environ["GROUP16_DEVICE_WARNING"])
st.sidebar.caption(f"Execution device · {device.upper()}")
categories = discover_categories(dataset)
if not categories:
    st.error(f"No valid MVTec AD categories found in {dataset}.")
    st.markdown("Download the categories you want from the [official MVTec AD page]"
                "(https://www.mvtec.com/company/research/datasets/mvtec-ad), then extract the folders into `Dataset/`. "
                "One extra parent directory is also supported.")
    st.code("Dataset/\n  bottle/\n    train/good/\n    test/good/\n    test/broken_large/\n    ground_truth/broken_large/", language=None)
    st.stop()


@st.cache_data(show_spinner="Checking dataset images and ground truth")
def checked_manifest(root, category, inventory, config):
    return validate_category(root, category, config)


category = st.sidebar.selectbox("Product category", list(categories),
                                format_func=lambda name: name.replace("_"," ").title())
root = categories[category]
try:
    manifest = checked_manifest(root,category,file_inventory(root,category),CONFIG)
    folder, academic = compatible_folder(category,manifest,CONFIG,RESULTS,cache)
except (OSError, ValueError) as error:
    st.error(f"{category.replace('_',' ').title()} cannot be prepared. {error}")
    st.info("Check that the category contains the original images and matching ground-truth masks.")
    st.stop()

if not complete(folder,academic=academic):
    st.info("Prepare this category to enable live inspection, decision economics and simulated SPC.")
    st.caption("Preparation fits both models using the normal training images and may take several minutes on CPU. "
               "The first PatchCore use may download pretrained weights.")
    if st.button("Prepare category", type="primary"):
        with st.status("Preparing category",expanded=True) as status:
            try:
                prepare_category(root,category,manifest,CONFIG,device,folder,status.write)
            except Timeout:
                status.update(label="Preparation is running in another session. Refresh when it completes.",state="error")
            except (OSError, ValueError, RuntimeError) as error:
                status.update(label="Category preparation failed",state="error")
                st.error(f"{error}. Check the dataset, free disk space and connection to the pretrained model host.")
            else:
                status.update(label="Category ready",state="complete")
                st.rerun()
    st.stop()

st.caption("Original academic benchmark" if academic else "Additional category · locally prepared experiment")
cost = dict(CONFIG["cost"])
cost["p"] = st.sidebar.slider("Production defects (%)", .1, 20., cost["p"]*100, .1)/100
cost["fp"] = st.sidebar.number_input("False reject cost ($)", min_value=0., value=float(cost["fp"]))
cost["fn"] = st.sidebar.number_input("Escaped defect cost ($)", min_value=0., value=float(cost["fn"]))
cost["tp"] = st.sidebar.number_input("Detected defect handling cost ($)", min_value=0., value=float(cost["tp"]))
cost["tn"] = st.sidebar.number_input("Correct accept cost ($)", min_value=0., value=float(cost["tn"]))
ai_unit_cost = st.sidebar.number_input("Additional AI cost per product ($)", min_value=0., value=0., step=.01)
inspection_policy = st.sidebar.radio("Live inspection threshold", ["economic", "f1"],
                                     format_func=lambda p: {"economic":"Cost-optimized", "f1":"F1-optimized"}[p])
cost["volume"] = st.sidebar.number_input("Production volume", min_value=1, value=cost["volume"])
inspection, economics, process = st.tabs(["Live inspection", "Decision economics", "Simulated SPC"])
thresholds = {}
with economics:
    st.write("Thresholds are selected on validation images. Production costs are projections from held-out error rates.")
    results = []
    for model in ("baseline", "patchcore"):
        val = pd.read_csv(folder/f"{model}_validation.csv")
        test = pd.read_csv(folder/f"{model}_test.csv")
        curve = sweep(val.label, val.score, cost)
        selected = choose(curve, "economic")
        thresholds[model] = choose(curve, inspection_policy).threshold
        st.subheader(model.title())
        st.caption(f"Cost-optimized validation threshold: {selected.threshold:.3f}")
        st.line_chart(curve[np.isfinite(curve.threshold)].set_index("threshold")[["expected_cost"]])
        for policy in ("f1", "economic"):
            cut = choose(curve, policy).threshold
            result = evaluate(test.label, test.score>=cut, cost)
            results.append(dict(model=model, policy=policy, threshold=cut, **result))
    comparison = pd.DataFrame(results)
    st.dataframe(comparison, hide_index=True)
    with st.expander("Technical evaluation"):
        if academic:
            image_metrics = pd.read_csv(RESULTS/"image.csv").query("category == @category")
            pixel_metrics = pd.read_csv(RESULTS/"pixel.csv").query("category == @category")
            technical = image_metrics.merge(pixel_metrics,on=["category","model","split"],validate="one_to_one")
        else:
            technical = pd.read_csv(folder/"metrics.csv")
        st.dataframe(technical, hide_index=True)
    economic_costs = comparison[comparison.policy=="economic"].set_index("model").production_cost
    gross = economic_costs.baseline - economic_costs.patchcore
    left, right = st.columns(2)
    left.metric("Projected gross PatchCore savings", f"${gross:,.2f}")
    right.metric("Projected net PatchCore savings", f"${gross-ai_unit_cost*cost['volume']:,.2f}")

with inspection:
    samples = manifest[manifest.split=="test"].image.tolist()
    source = st.radio("Image source", ["Dataset sample", "Upload"], horizontal=True)
    if source == "Dataset sample":
        selected = st.selectbox("Held-out sample", samples)
        if not (root/selected).is_file():
            st.warning("Restore the selected dataset image or upload an image.")
            bgr = None
        else:
            bgr = decode(root/selected)
    else:
        st.caption("Use images of the selected product under comparable lighting, framing and scale.")
        uploaded = st.file_uploader("Upload a product photo", type=["png", "jpg", "jpeg"])
        bgr = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR) if uploaded else None
        if uploaded and bgr is None:
            st.error("The image could not be decoded.")
    if bgr is not None:
        if st.button("Run live inference", type="primary"):
            rgb = resize_rgb(bgr, CONFIG["image_size"])
            columns = st.columns(3)
            columns[0].image(rgb, caption="Input", use_container_width=True)
            try:
                with st.spinner("Loading fitted models"):
                    models = load_models(folder, device)
            except (OSError, RuntimeError) as error:
                st.error(f"Models could not be loaded. Check local storage and first-use internet access. {error}")
                st.stop()
            for column, (name, model) in zip(columns[1:], models.items(), strict=True):
                start = perf_counter()
                score, anomaly = model(rgb)
                latency = (perf_counter()-start)*1000
                heat = cv2.normalize(anomaly, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                heat = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
                overlay = cv2.addWeighted(rgb, .55, heat, .45, 0)
                decision = "REJECT" if score>=thresholds[name] else "ACCEPT"
                column.metric(name.title(), decision)
                column.image(heat, caption="Anomaly map", use_container_width=True)
                column.image(overlay, caption=f"Raw score {score:.3f}, threshold {thresholds[name]:.3f} · {latency:.1f} ms",
                             use_container_width=True)
            st.caption("Heatmap colors are scaled for each display. Decisions use raw image scores. Scores are not defect probabilities.")

with process:
    st.write("Simulated production batches using the default economic policy and 200 products per batch.")
    spc_path = (RESULTS if academic else folder)/"spc.csv"
    if spc_path.exists():
        model = st.selectbox("Chart model", list(thresholds))
        scenario = st.selectbox("Production scenario", ["stable", "abrupt", "gradual"])
        frame = pd.read_csv(spc_path).query("category == @category and model == @model and scenario == @scenario")
        st.line_chart(frame.set_index("batch")[["reject_fraction", "center", "lcl", "ucl"]])
        st.metric("Signal batches", int(frame.alarm.sum()))
        if scenario != "stable":
            st.caption("Simulated prevalence change begins at batch 20.")
        st.dataframe(frame.loc[frame.alarm, ["batch","prevalence","reject_fraction"]], hide_index=True)
