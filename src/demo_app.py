"""
Local demonstration app for the maize leaf disease models (research prototype).

Run (from the project root, after export_demo_models.py):
    streamlit run src/demo_app.py

Two models are available:
  * End-to-end CNN   fine-tuned MobileNetV2 with a softmax layer
  * Hybrid           fine-tuned backbone -> GA-selected features -> linear SVM
Images are processed locally and are not stored.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision import transforms

from finetune_cnn import build_model, eval_transform
from ft_common import CLASS_NAMES, PROJECT_ROOT, load_manifest

MODEL_DIR = PROJECT_ROOT / "models"

# Results reported in the thesis (test set), shown for reference only.
REPORTED = {
    "End-to-end CNN": "test accuracy 97.40%, macro-F1 0.9635 (thesis, Section Results)",
    "Hybrid": "test accuracy 96.71 ± 0.64% over five GA seeds with about 35 features "
              "(thesis, Section Results)",
}


# --------------------------------------------------
# Loading
# --------------------------------------------------

@st.cache_resource
def load_models():
    cnn = build_model(pretrained=False)
    cnn.load_state_dict(torch.load(MODEL_DIR / "mobilenetv2_full.pt", map_location="cpu"))
    cnn.eval()

    backbone = build_model(pretrained=False)
    backbone.load_state_dict(torch.load(MODEL_DIR / "mobilenetv2_partA.pt", map_location="cpu"))
    backbone.eval()

    bundle = joblib.load(MODEL_DIR / "demo_hybrid_svm.joblib")
    manifest = json.loads((MODEL_DIR / "demo_manifest.json").read_text())
    return cnn, backbone, bundle, manifest


@st.cache_data
def load_test_rows():
    manifest = load_manifest()
    return manifest[manifest["split"] == "test"].reset_index(drop=True)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict_cnn(model, x):
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].numpy()
    return probs, (time.perf_counter() - t0) * 1000


def predict_hybrid(backbone, bundle, x):
    t0 = time.perf_counter()
    with torch.no_grad():
        feats = F.adaptive_avg_pool2d(backbone.features(x), (1, 1)).flatten(1).numpy()
    t1 = time.perf_counter()
    scores = bundle["pipeline"].decision_function(feats[:, bundle["indices"]])[0]
    exp = np.exp(scores - scores.max())
    probs = exp / exp.sum()  # relative scores, not calibrated probabilities
    t2 = time.perf_counter()
    return probs, (t1 - t0) * 1000, (t2 - t1) * 1000


def grad_cam(model, x, class_index):
    """Grad-CAM on the last convolutional block of MobileNetV2."""
    store = {}
    layer = model.features[-1]

    def forward_hook(_module, _inputs, output):
        store["activations"] = output
        output.register_hook(lambda grad: store.__setitem__("gradients", grad))

    handle = layer.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            model.zero_grad()
            out = model(x)
            out[0, class_index].backward()
    finally:
        handle.remove()

    weights = store["gradients"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["activations"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy()


def overlay(cropped_image, cam):
    base = np.asarray(cropped_image.convert("RGB"), dtype=np.float32) / 255.0
    heat = colormaps["jet"](cam)[..., :3].astype(np.float32)
    return np.clip(0.55 * base + 0.45 * heat, 0, 1)


# --------------------------------------------------
# Interface
# --------------------------------------------------

def show_result(title, probs, threshold, extra_caption):
    best = int(np.argmax(probs))
    st.subheader(title)
    st.metric("Prediction", CLASS_NAMES[best], f"{probs[best] * 100:.1f}% confidence",
              delta_color="off")
    if probs[best] < threshold:
        st.warning("Low confidence: the result is uncertain. Try a clearer photo of a "
                   "single leaf, or ask a plant-health expert.")
    st.bar_chart(pd.Series(probs, index=CLASS_NAMES))
    st.caption(extra_caption)
    return best


def main():
    st.set_page_config(page_title="Maize leaf disease demo", layout="wide")
    st.title("Maize leaf disease detection: research prototype")
    st.info("Trained on laboratory images of the PlantVillage dataset. Not validated on "
            "field images and not a substitute for a plant-health expert.")

    needed = [MODEL_DIR / n for n in ("mobilenetv2_full.pt", "mobilenetv2_partA.pt",
                                      "demo_hybrid_svm.joblib", "demo_manifest.json")]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        st.error(f"Missing model files: {', '.join(missing)}. "
                 "Run `python src/export_demo_models.py` first.")
        st.stop()

    cnn, backbone, bundle, manifest = load_models()
    transform = eval_transform()

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Model", ["Compare both", "End-to-end CNN", "Hybrid"])
        threshold = st.slider("Low-confidence threshold", 0.3, 0.95, 0.6, 0.05)
        show_cam = st.checkbox("Show Grad-CAM for the CNN", value=True)
        st.divider()
        st.caption("Reported results")
        for name, text in REPORTED.items():
            st.caption(f"**{name}:** {text}")
        st.caption(f"Hybrid subset: {manifest['hybrid_selected_features']} of 1,280 features "
                   f"(GA run {manifest['hybrid_source_experiment']}).")

    source = st.radio("Image source", ["Upload a photo", "Use the camera",
                                       "Example from the test set"], horizontal=True)
    image, true_label = None, None

    if source == "Upload a photo":
        file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
        if file is not None:
            image = Image.open(file).convert("RGB")
    elif source == "Use the camera":
        shot = st.camera_input("Take a photo of one leaf")
        if shot is not None:
            image = Image.open(shot).convert("RGB")
    else:
        rows = load_test_rows()
        if st.button("Pick a random test image") or "example_idx" not in st.session_state:
            st.session_state["example_idx"] = int(np.random.randint(len(rows)))
        row = rows.iloc[st.session_state["example_idx"]]
        image = Image.open(PROJECT_ROOT / row["image_path"]).convert("RGB")
        true_label = row["class_name"]

    if image is None:
        st.stop()

    cropped = transforms.CenterCrop(224)(transforms.Resize(256)(image))
    x = transform(image).unsqueeze(0)

    left, right = st.columns([1, 2])
    with left:
        st.image(image, caption="Input image")
        if true_label:
            st.caption(f"True label (test set): **{true_label}**")

    with right:
        cols = st.columns(2 if mode == "Compare both" else 1)
        slot = iter(cols)
        predictions = {}

        if mode in ("Compare both", "End-to-end CNN"):
            probs, ms = predict_cnn(cnn, x)
            with next(slot):
                best = show_result("End-to-end CNN", probs, threshold,
                                   f"Softmax probabilities. CNN forward pass: {ms:.0f} ms.")
            predictions["End-to-end CNN"] = best
            cnn_probs = probs

        if mode in ("Compare both", "Hybrid"):
            probs, cnn_ms, svm_ms = predict_hybrid(backbone, bundle, x)
            with next(slot):
                best = show_result(
                    "Hybrid: GA subset + SVM", probs, threshold,
                    f"Relative SVM scores (softmax of decision values), not calibrated "
                    f"probabilities. Backbone: {cnn_ms:.0f} ms, SVM stage: {svm_ms:.2f} ms.")
            predictions["Hybrid"] = best

    if true_label:
        for name, best in predictions.items():
            correct = CLASS_NAMES[best] == true_label
            (st.success if correct else st.error)(
                f"{name}: {'correct' if correct else 'wrong'} ({CLASS_NAMES[best]})")

    if show_cam and mode in ("Compare both", "End-to-end CNN"):
        st.subheader("Where the CNN looks (Grad-CAM)")
        cam = grad_cam(cnn, x, int(np.argmax(cnn_probs)))
        c1, c2 = st.columns(2)
        c1.image(cropped, caption="Centre crop used by the model")
        c2.image(overlay(cropped, cam),
                 caption=f"Heat map for: {CLASS_NAMES[int(np.argmax(cnn_probs))]}")
        st.caption("Bright areas contributed most to the prediction. If they cover the "
                   "background instead of the lesions, the prediction is not reliable.")


if __name__ == "__main__":
    main()
