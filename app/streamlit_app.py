"""Frontend: steel surface defect classifier with lighting simulation.

Run from the repository root:

    streamlit run app/streamlit_app.py

Upload a steel-surface image (or pick a sample), choose a preprocessing method
(none, CLAHE, Retinex), optionally simulate uneven lighting, and see the predicted
defect class with its confidence. This is a course demonstration, not a validated
industrial inspection system.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from steeldefect import config as C
from steeldefect.experiment import load_preprocess_params
from steeldefect.inference import classify, load_checkpoint, prepare_single

st.set_page_config(page_title="Steel Defect Recognition", page_icon="🔩", layout="wide")

# "outputs" holds the full run (for example from Kaggle). "outputs_reduced_cpu" holds the small
# CPU verification run that is shipped with the repository so the app works right after cloning.
RESULT_DIRS = [ROOT / "outputs", ROOT / "outputs_reduced_cpu"]
SAMPLES_DIR = ROOT / "app" / "samples"


# --------------------------------------------------------------------------- #
# Cached helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def get_model(path: str):
    return load_checkpoint(path)


def list_checkpoints() -> list[Path]:
    found = []
    for d in RESULT_DIRS:
        if (d / "models").exists():
            found += sorted((d / "models").glob("*.pt"))
    return found


def label_checkpoint(p: Path) -> str:
    return p.stem + ("  (reduced CPU run)" if p.parents[1].name == "outputs_reduced_cpu" else "")


def results_dir() -> Path | None:
    """First results folder that contains aggregated tables or figures."""
    for d in RESULT_DIRS:
        if (d / "tables" / "summary_macro_f1.md").exists() or list((d / "figures").glob("macro_f1_by_condition_*.png")):
            return d
    return None


def list_samples() -> list[Path]:
    return sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []


def to_gray(file_or_path) -> np.ndarray:
    img = Image.open(file_or_path).convert("L")
    return np.array(img, dtype=np.uint8)


def nice(name: str) -> str:
    return name.replace("_", " ")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("Settings")
ckpts = list_checkpoints()
if not ckpts:
    st.sidebar.error("No trained model found. Run scripts/04_train_evaluate.py first (see README).")

ckpt_path = st.sidebar.selectbox("Model", ckpts, format_func=label_checkpoint) if ckpts else None
model = meta = None
if ckpt_path is not None:
    model, meta = get_model(str(ckpt_path))
    st.sidebar.caption(
        f"{C.MODEL_LABELS.get(meta['model'], meta['model'])}  \n"
        f"Trained with {C.PIPELINE_LABELS[meta['pipeline']]}  \n"
        f"Input size {meta['img_size']} px, seed {meta['seed']}"
    )

def params_for(pipe: str) -> dict:
    """Preprocessing settings: the ones stored with the model for its own pipeline, else the pilot choice."""
    if meta and pipe == meta["pipeline"]:
        return meta.get("pipeline_params", {})
    return load_preprocess_params(ckpt_path.parents[1])[pipe]


pipe_default = C.PIPELINES.index(meta["pipeline"]) if meta else 0
pipeline = st.sidebar.radio(
    "Preprocessing before classification", C.PIPELINES, index=pipe_default,
    format_func=lambda p: C.PIPELINE_LABELS[p],
    help="The model was trained with one pipeline. Using another one at test time is allowed, "
         "but usually lowers accuracy.",
)
condition = st.sidebar.selectbox(
    "Simulate uneven lighting", C.CONDITIONS, format_func=nice,
    help="Adds gradient, shadow or glare to the image before preprocessing (same code as the experiments).",
)
if meta and pipeline != meta["pipeline"]:
    st.sidebar.warning(f"This model was trained with {meta['pipeline']}, you selected {pipeline}.")

st.sidebar.markdown("---")
st.sidebar.caption("Group 29, Pattern Recognition. Demonstration only, not a validated inspection system.")

# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
st.title("Steel Surface Defect Recognition Under Uneven Illumination")
tab_classify, tab_robust, tab_results, tab_about = st.tabs(
    ["Classify an image", "Robustness check", "Project results", "About"]
)

with tab_classify:
    c_up, c_sample = st.columns(2)
    upload = c_up.file_uploader("Upload a steel surface image (BMP, PNG, JPG)", type=["bmp", "png", "jpg", "jpeg"])
    samples = list_samples()
    sample = c_sample.selectbox("...or pick a sample image", samples, format_func=lambda p: p.stem.replace("_", " ")) if samples else None

    source = upload if upload is not None else sample
    img = to_gray(source) if source is not None else None

    if img is None:
        st.info("Upload an image or choose a sample to start.")
    elif model is None:
        st.warning("Train a model first (see README).")
    else:
        probs, net_input = classify(model, meta, img, pipeline=pipeline, params=params_for(pipeline),
                                    condition=condition)
        lit = prepare_single(img, "P0", img.shape[0], None, condition)
        k = int(probs.argmax())
        names = meta["class_names"]

        col1, col2, col3 = st.columns(3)
        col1.image(img, caption="Original", clamp=True, width="stretch")
        col2.image(lit, caption=f"After lighting: {nice(condition)}", clamp=True, width="stretch")
        col3.image(net_input, caption=f"Network input ({C.PIPELINE_LABELS[pipeline]})", clamp=True, width="stretch")

        m1, m2 = st.columns(2)
        m1.metric("Predicted defect", nice(names[k]))
        m2.metric("Confidence", f"{probs[k] * 100:.1f}%")
        if probs[k] < 0.6:
            st.warning("Low confidence: the model is unsure about this image.")

        st.subheader("Class probabilities")
        chart = pd.DataFrame({"probability": probs}, index=[nice(n) for n in names])
        st.bar_chart(chart, horizontal=True)

with tab_robust:
    st.write("Classifies the **same image** under all seven lighting conditions with the selected "
             "preprocessing. A changed prediction shows that lighting alone can fool the classifier.")
    if img is None or model is None:
        st.info("Choose an image and a model on the first tab.")
    else:
        rows = []
        params = params_for(pipeline)
        base_pred = None
        for cond in C.CONDITIONS:
            p, _ = classify(model, meta, img, pipeline=pipeline, params=params, condition=cond)
            kk = int(p.argmax())
            if cond == "clean":
                base_pred = kk
            rows.append({"Lighting": nice(cond), "Prediction": nice(meta["class_names"][kk]),
                         "Confidence": f"{p[kk] * 100:.1f}%",
                         "Same as clean?": "yes" if kk == base_pred else "NO"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        cols = st.columns(len(C.CONDITIONS))
        for c, cond in zip(cols, C.CONDITIONS):
            c.image(prepare_single(img, pipeline, 128, params, cond),
                    caption=nice(cond), clamp=True, width="stretch")

with tab_results:
    rd = results_dir()
    if rd is None:
        st.info("No results yet. Run scripts/04_train_evaluate.py and scripts/05_aggregate_results.py.")
    else:
        if rd.name == "outputs_reduced_cpu":
            st.warning("These are the results of a small CPU verification run (custom CNN and ResNet-18 trained from "
                       "scratch, 128 px, custom CNN with three seeds, ResNet-18 with one seed). The full run with ImageNet ResNet-18 is made with the Kaggle notebook.")
        st.write(f"Figures and tables produced by the experiment scripts (folder `{rd.name}/`).")
        summary = rd / "tables" / "summary_macro_f1.md"
        if summary.exists():
            st.subheader("Macro F1-score on the test set (mean over seeds)")
            st.markdown(summary.read_text())
        figs = sorted((rd / "figures").glob("macro_f1_by_condition_*.png")) \
            + sorted((rd / "figures").glob("model_comparison_macro_f1_*.png")) \
            + sorted((rd / "figures").glob("confusion_grid_*.png"))
        for fig in figs:
            st.image(str(fig), width="stretch")

with tab_about:
    st.markdown(
        """
**Project.** Investigates how simulated uneven lighting (gradient, shadow, glare) affects defect
classification on the public NEU-CLS dataset (6 classes, 1,800 grayscale images), and whether CLAHE or
multi-scale Retinex preprocessing reduces the loss.

**Models.** A compact custom CNN trained from scratch and an ImageNet-pretrained ResNet-18 (transfer learning).

**Classes.** crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.

**Limits.** Lighting is simulated, not recorded in a real mill. Results describe one dataset and one data split.
This interface demonstrates the workflow and is not a validated inspection system.
"""
    )
