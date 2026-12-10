"""Local browser demo for the bundled MRI classifier."""
from PIL import Image
import streamlit as st

from demo import ROOT, classify_image, evaluate_report, load_demo_model
from preprocessing.classifier_preprocessing import preprocess_classifier_image

EXAMPLES = ROOT / "demo-images"
CLASS_NAMES = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumor"}
IMAGE_TYPES = ("jpg", "jpeg", "png")


@st.cache_resource
def load_model():
    print("[Model] Loading the checkpoint on CPU…", flush=True)
    model, classes = load_demo_model()
    print(f"[Model] Ready. Classes: {', '.join(classes)}", flush=True)
    return model, classes


def show_single_image():
    source = st.radio("Image source", ["Demo image", "Upload an image"], horizontal=True)
    expected = None
    if source == "Demo image":
        category = st.selectbox("Example category", list(CLASS_NAMES), format_func=CLASS_NAMES.get)
        examples = sorted(
            path for path in (EXAMPLES / category).glob("*")
            if path.is_file() and path.suffix[1:].lower() in IMAGE_TYPES
        )
        if not examples:
            st.info("There are no demo images in this category.")
            return
        image_source = st.selectbox("Example image", examples, format_func=lambda path: path.name)
        expected = CLASS_NAMES[category]
    else:
        image_source = st.file_uploader("Choose a JPG or PNG", type=IMAGE_TYPES)
        if image_source is None:
            return

    try:
        with Image.open(image_source) as image:
            original = image.convert("RGB")
        preview = preprocess_classifier_image(original)
    except (OSError, Image.DecompressionBombError):
        st.error("Could not open that image. Try a valid JPG or PNG.")
        return

    before, after = st.columns(2)
    before.image(original, caption=f"Original · {original.width} × {original.height}", width=224)
    after.image(preview, caption="After preprocessing · 224 × 224", width=224)

    if st.button("Classify image", type="primary"):
        try:
            model, classes = load_model()
            print(
                f"[Single image] Running inference on a {original.width} × {original.height} "
                f"image ({source.lower()}).",
                flush=True,
            )
            label, score = classify_image(original, model, classes)
            print(f"[Single image] Prediction: {label} (model score: {score:.2%})", flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not run the classifier: {error}")
            return
        st.metric("Predicted class", CLASS_NAMES.get(label, label))
        score_text = f"{score * 100:.1f}".removesuffix(".0")
        st.caption(f"Model score: {score_text}%")
        if expected is not None:
            st.write(f"Example label: **{expected}**")


def show_batch_report():
    st.subheader("Bundled report subset")
    st.write("Classify every image in the bundle and generate a report.")

    if st.button("Run batch evaluation", type="primary"):
        st.session_state.pop("batch_report", None)
        progress = st.progress(0, text="Loading the classifier on CPU…")

        def update_progress(done, total):
            progress.progress(done / total, text=f"Classified {done:,} of {total:,} images")
            if done % 160 == 0 or done == total:
                print(f"[Batch] Classified {done:,} of {total:,} images.", flush=True)

        try:
            model, classes = load_model()
            print("[Batch] Starting CPU inference on the bundled images.", flush=True)
            report = evaluate_report(model, classes, update_progress)
            st.session_state["batch_report"] = report
            print(f"[Batch] {report.splitlines()[0]}", flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not run the batch evaluation: {error}")
        finally:
            progress.empty()

    if "batch_report" in st.session_state:
        st.code(st.session_state["batch_report"], language="text")


st.set_page_config(page_title="MRI classifier demo")
st.title("MRI classifier demo")
st.html("""
<style>
    .demo-subtitle {
        font-size: 1.25rem;
        font-weight: 500;
    }
    [data-testid="stCaptionContainer"] p,
    [data-testid="stImageCaption"] p,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stTabs"] [role="tab"] p,
    [data-testid="stButton"] p {
        font-size: 1.0625rem;
    }
    [data-testid="stCode"] code {
        font-size: 1rem;
    }
</style>
<p class="demo-subtitle">EfficientNet-B0 · CPU inference</p>
""")
single_tab, batch_tab = st.tabs(["Single image", "Batch report"])
with single_tab:
    show_single_image()
with batch_tab:
    show_batch_report()
