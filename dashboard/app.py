
# ============================================================
# MX01 - Industrial Visual Inspection
# Streamlit application navigation shell
# ============================================================

import sys
import shutil
import urllib.request
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
import altair as alt

from PIL import Image
from torchvision import transforms


# ------------------------------------------------------------
# PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_DOWNLOAD_URL = (
    "https://github.com/kavin0535/DL-Industrial-Visual-Inspection/"
    "releases/download/v1.0.0/best_resnet18.pth"
)

from dashboard.ui.styles import inject_base_styles
from dashboard.ui.components import (
    status_badge,
    page_header,
    kpi_card,
    banner_card,
    section_label,
    score_ring,
    hero_card,
    empty_state_card,
)

from src.config import (
    BEST_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    DEVICE,
    IMAGE_SIZE,
    CLASS_NAMES,
)

from src.model import build_model

from src.database import (
    initialize_database,
    save_inspection,
    get_inspection_history,
    get_inspection_summary,
)


# ------------------------------------------------------------
# STREAMLIT CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="MX01 Industrial Visual Inspection",
    page_icon="MX",
    layout="wide",
)

inject_base_styles()
initialize_database()


# ------------------------------------------------------------
# SIDEBAR BRANDING
# ------------------------------------------------------------

st.sidebar.markdown(
    """
    <div class="mx-sidebar-brand">
      <div class="mx-logo">MX</div>
      <div>
        <div class="mx-brand-name">MX01 Inspect</div>
        <div class="mx-brand-sub">INDUSTRIAL AI</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# MODEL CHECKPOINT DOWNLOAD
# ------------------------------------------------------------

def ensure_model_checkpoint():

    # Use the existing local checkpoint whenever available.
    if BEST_MODEL_PATH.exists():
        return BEST_MODEL_PATH

    BEST_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = BEST_MODEL_PATH.with_suffix(".download")

    try:
        with st.spinner("Downloading trained inspection model..."):

            request = urllib.request.Request(
                MODEL_DOWNLOAD_URL,
                headers={"User-Agent": "MX01-Industrial-Inspection"},
            )

            with urllib.request.urlopen(
                request,
                timeout=120,
            ) as response:

                with open(temporary_path, "wb") as file:
                    shutil.copyfileobj(response, file)

        # Check that the downloaded file is not empty or obviously incomplete.
        if (
            not temporary_path.exists()
            or temporary_path.stat().st_size < 1_000_000
        ):
            raise RuntimeError(
                "Downloaded model checkpoint is missing or incomplete."
            )

        # Move the completed download into the final checkpoint location.
        temporary_path.replace(BEST_MODEL_PATH)

    except Exception as error:

        if temporary_path.exists():
            temporary_path.unlink()

        raise RuntimeError(
            f"Unable to download model checkpoint: {error}"
        ) from error

    return BEST_MODEL_PATH


# ------------------------------------------------------------
# MODEL LOADING
# ------------------------------------------------------------

@st.cache_resource
def load_model():

    checkpoint_path = ensure_model_checkpoint()

    # The trained checkpoint already contains the model weights.
    # Therefore, ImageNet weights are not needed during inference.
    model = build_model(pretrained=False)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    return model


# ------------------------------------------------------------
# IMAGE PREPROCESSING
# ------------------------------------------------------------

def preprocess_image(image):

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    input_tensor = transform(image)

    return input_tensor.unsqueeze(0).to(DEVICE)


# ------------------------------------------------------------
# MODEL PREDICTION
# ------------------------------------------------------------

def predict_image(model, input_tensor):

    model.eval()

    with torch.no_grad():

        probabilities = torch.softmax(
            model(input_tensor),
            dim=1,
        )[0]

        predicted_index = torch.argmax(
            probabilities
        ).item()

        confidence = probabilities[
            predicted_index
        ].item()

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

    return (
        predicted_class,
        predicted_index,
        confidence,
        probabilities.cpu().numpy(),
    )


# ------------------------------------------------------------
# GRAD-CAM IMPLEMENTATION
# ------------------------------------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activations
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self.save_gradients
        )

    def save_activations(self, module, input, output):

        self.activations = output.detach()

    def save_gradients(self, module, grad_input, grad_output):

        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class):

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        score = output[0, target_class]
        score.backward()

        weights = torch.mean(
            self.gradients,
            dim=(2, 3),
            keepdim=True,
        )

        cam = torch.sum(
            weights * self.activations,
            dim=1,
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze()

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu().numpy()

    def remove_hooks(self):

        self.forward_handle.remove()
        self.backward_handle.remove()


def generate_gradcam(model, input_tensor, target_class):

    target_layer = model.layer4[-1]

    gradcam = GradCAM(
        model,
        target_layer,
    )

    try:

        with torch.enable_grad():

            heatmap = gradcam.generate(
                input_tensor,
                target_class,
            )

    finally:

        gradcam.remove_hooks()

    return heatmap


# ------------------------------------------------------------
# GRAD-CAM VISUALIZATION
# ------------------------------------------------------------

def draw_suspicious_regions(
    original_image,
    heatmap,
    threshold=0.60,
):

    resized_heatmap = cv2.resize(
        heatmap,
        (
            original_image.shape[1],
            original_image.shape[0],
        ),
    )

    heatmap_uint8 = np.uint8(
        resized_heatmap * 255
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB,
    )

    overlay = cv2.addWeighted(
        original_image,
        0.55,
        colored_heatmap,
        0.45,
        0,
    )

    mask = np.uint8(
        resized_heatmap >= threshold
    ) * 255

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    result_image = original_image.copy()
    box_count = 0

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if w * h < 50:
            continue

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2,
        )

        box_count += 1

    return (
        colored_heatmap,
        overlay,
        result_image,
        box_count,
    )


# ============================================================
# PAGE 1 - OVERVIEW
# ============================================================

def overview():

    page_header(
        "QUALITY CONTROL",
        "Inspection Overview",
        model_ready=model_ready,
    )

    history = get_inspection_history()
    summary = get_inspection_summary()

    total = summary["total_inspections"] or 0
    defective = summary["defective_count"] or 0
    non_defective = summary["non_defective_count"] or 0
    review = summary["review_count"] or 0

    defect_rate = (
        defective / total * 100
        if total
        else 0.0
    )

    banner_card(
        "MX01 Industrial Visual Inspection",
        "Casting product quality analysis • Live SQLite inspection data",
        "Inspection Ready",
        icon="MX",
        tag="MX01",
    )

    metric_cols = st.columns(4)

    metric_items = [
        (
            "Total Inspections",
            total,
            "Saved live records",
            "▦",
            "#5B5BF0",
        ),
        (
            "Defective",
            defective,
            "Predicted defective",
            "!",
            "#EF4444",
        ),
        (
            "Non-Defective",
            non_defective,
            "Predicted non-defective",
            "✓",
            "#22C55E",
        ),
        (
            "Defect Rate",
            f"{defect_rate:.2f}%",
            "Defective share",
            "%",
            "#14B8D4",
        ),
    ]

    for col, item in zip(metric_cols, metric_items):

        with col:
            kpi_card(*item)

    with st.container(border=True):

        action_left, action_right = st.columns([2, 1])

        with action_left:

            st.markdown(
                '<div class="mx-action-title">Ready to inspect a casting?</div>'
                '<div class="mx-action-caption">Upload an image and run the configured ResNet18 model.</div>',
                unsafe_allow_html=True,
            )

        with action_right:

            if st.button(
                "Start New Inspection",
                type="primary",
                use_container_width=True,
                key="overview_start",
                help="Open Live Inspection",
            ):

                st.switch_page(live_inspection_page)

    if not history:

        empty_state_card(
            "No inspection records yet",
            "Complete and save an inspection to populate live overview data.",
        )

        return

    chart_data = pd.DataFrame({
        "Status": ["PASS", "FAIL", "REVIEW"],
        "Count": [
            sum(record["status"] == "PASS" for record in history),
            sum(record["status"] == "FAIL" for record in history),
            sum(record["status"] == "REVIEW" for record in history),
        ],
    })

    chart = (
        alt.Chart(chart_data)
        .mark_bar(
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5,
        )
        .encode(
            x=alt.X("Status:N", title=None),
            y=alt.Y(
                "Count:Q",
                title="Inspections",
                scale=alt.Scale(
                    domain=[
                        0,
                        max(1, int(chart_data["Count"].max())),
                    ]
                ),
            ),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["PASS", "FAIL", "REVIEW"],
                    range=["#218739", "#C83C43", "#B7791F"],
                ),
                legend=None,
            ),
        )
        .properties(height=240)
    )

    chart_col, recent_col = st.columns([1, 1.35])

    with chart_col:

        st.subheader("Status Distribution")
        st.caption("Live SQLite data")

        st.altair_chart(
            chart,
            use_container_width=True,
        )

    with recent_col:

        st.subheader("Recent Inspections")

        recent_df = pd.DataFrame(history).head(8)

        if not recent_df.empty:

            recent_df = recent_df[
                [
                    "inspection_time",
                    "filename",
                    "predicted_class",
                    "confidence",
                    "status",
                ]
            ].copy()

            recent_df["predicted_class"] = (
                recent_df["predicted_class"]
                .str.replace("_", " ")
                .str.title()
            )

            recent_df["confidence"] = (
                recent_df["confidence"] * 100
            ).map(
                lambda value: f"{value:.2f}%"
            )

            recent_df = recent_df.rename(
                columns={
                    "inspection_time": "Time",
                    "filename": "Filename",
                    "predicted_class": "Prediction",
                    "confidence": "Confidence",
                    "status": "Status",
                }
            )

            st.dataframe(
                recent_df,
                use_container_width=True,
                hide_index=True,
            )


# ============================================================
# PAGE 2 - LIVE INSPECTION
# ============================================================

def live_inspection():

    page_header(
        "QUALITY CONTROL",
        "Live Inspection",
        model_ready=model_ready,
    )

    section_label("Image Input")

    uploaded_file = st.file_uploader(
        "Casting product image",
        type=["jpg", "jpeg", "png"],
        key="live_uploaded_file",
        help="Accepted formats: JPG, JPEG, and PNG",
    )

    with st.container(border=True):

        control_left, inspect_right, reset_right = st.columns(
            [3, 1.2, 0.8]
        )

        with control_left:

            if uploaded_file is None:

                st.markdown(
                    '<div class="mx-control-status">Waiting for a casting image</div>',
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    '<div class="mx-control-status mx-control-ready">Image ready for inspection</div>',
                    unsafe_allow_html=True,
                )

        with inspect_right:

            inspect_clicked = st.button(
                "Inspect Image",
                type="primary",
                use_container_width=True,
                key="inspect_image",
                disabled=uploaded_file is None,
                help="Run the configured ResNet18 inspection",
            )

        with reset_right:

            reset_clicked = st.button(
                "Reset",
                use_container_width=True,
                key="reset_live_inspection",
                help="Clear the uploaded image and result",
            )

    if reset_clicked:

        st.session_state.pop("latest_inspection", None)
        st.session_state.pop("latest_gradcam", None)
        st.rerun()

    if uploaded_file is None:

        st.session_state.pop("latest_inspection", None)
        st.session_state.pop("latest_gradcam", None)

        empty_state_card(
            "Upload a casting product image",
            "JPG, JPEG, or PNG • Preview and inspection remain on this device.",
        )

        return

    try:

        image = Image.open(uploaded_file).convert("RGB")
        original_image = np.array(image)

    except Exception as error:

        st.error(
            f"Unable to read the uploaded image: {error}"
        )

        return

    banner_card(
        uploaded_file.name,
        f"{uploaded_file.size / 1024:.1f} KB • Uploaded now",
        "File Ready",
        icon="IMG",
        tag=f"{image.width}×{image.height}",
    )

    _, preview_center, _ = st.columns([1, 2, 1])

    with preview_center:

        st.image(
            image,
            caption="Uploaded Casting Product",
            width=360,
        )

    if inspect_clicked:

        try:

            model = load_model()

            input_tensor = preprocess_image(image)

            with st.spinner("Running model inference..."):

                (
                    predicted_class,
                    predicted_index,
                    confidence,
                    probabilities,
                ) = predict_image(
                    model,
                    input_tensor,
                )

            if confidence < CONFIDENCE_THRESHOLD:

                inspection_status = "REVIEW"

            elif predicted_class == "defective":

                inspection_status = "FAIL"

            else:

                inspection_status = "PASS"

            st.session_state["latest_inspection"] = {
                "filename": uploaded_file.name,
                "predicted_class": predicted_class,
                "predicted_index": predicted_index,
                "confidence": float(confidence),
                "probabilities": probabilities.tolist(),
                "status": inspection_status,
            }

            st.session_state.pop(
                "latest_gradcam",
                None,
            )

            if predicted_class == "defective":

                with st.spinner(
                    "Generating model attention visualization..."
                ):

                    heatmap = generate_gradcam(
                        model,
                        input_tensor,
                        predicted_index,
                    )

                    gradcam_outputs = draw_suspicious_regions(
                        original_image,
                        heatmap,
                        threshold=0.60,
                    )

                    st.session_state["latest_gradcam"] = {
                        "colored_heatmap": gradcam_outputs[0],
                        "overlay": gradcam_outputs[1],
                        "result_image": gradcam_outputs[2],
                        "box_count": gradcam_outputs[3],
                    }

        except Exception as error:

            st.error(
                f"Unable to complete the inspection: {error}"
            )

            return

    result = st.session_state.get("latest_inspection")

    if result is None or result["filename"] != uploaded_file.name:
        return

    st.markdown(
        '<div class="mx-fade-in">',
        unsafe_allow_html=True,
    )

    banner_card(
        result["filename"],
        "Configured ResNet18 inspection complete",
        "Inspection Complete",
        icon="MX",
        tag=result["status"],
    )

    metric_cols = st.columns(4)

    metric_items = [
        (
            "Predicted Class",
            result["predicted_class"].replace("_", " ").title(),
            "Model prediction",
            "▦",
            "#5B5BF0",
        ),
        (
            "Confidence",
            f"{result['confidence'] * 100:.2f}%",
            "Predicted-class confidence",
            "%",
            "#14B8D4",
        ),
        (
            "Defective Prob.",
            f"{result['probabilities'][0] * 100:.2f}%",
            "Class 0 probability",
            "!",
            "#EF4444",
        ),
        (
            "Non-Defective Prob.",
            f"{result['probabilities'][1] * 100:.2f}%",
            "Class 1 probability",
            "✓",
            "#22C55E",
        ),
    ]

    for col, item in zip(metric_cols, metric_items):

        with col:
            kpi_card(*item)

    section_label("Inspection Outcome")

    left_card, right_card = st.columns([1, 1])

    with left_card:

        st.markdown(
            '<div class="mx-card">',
            unsafe_allow_html=True,
        )

        section_label("Confidence Analysis")

        score_ring(
            result["confidence"] * 100,
            result["status"],
        )

        level = (
            "Low"
            if result["confidence"] < 0.50
            else (
                "Moderate"
                if result["confidence"] < 0.80
                else "High"
            )
        )

        st.markdown(
            f'<div style="text-align:center;color:#AEB7D1;'
            f'font-size:12px;font-weight:700">{level} confidence</div>',
            unsafe_allow_html=True,
        )

        st.progress(
            float(result["probabilities"][0]),
            text=(
                f"Defective "
                f"{result['probabilities'][0] * 100:.2f}%"
            ),
        )

        st.progress(
            float(result["probabilities"][1]),
            text=(
                f"Non-defective "
                f"{result['probabilities'][1] * 100:.2f}%"
            ),
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with right_card:

        hero_card(
            result["status"],
            "Inspection Status",
            "PASS, FAIL, or REVIEW follows the configured confidence threshold.",
            [
                ("Base Threshold", f"{CONFIDENCE_THRESHOLD:.2f}"),
                (
                    "Demand Level",
                    "Low"
                    if result["status"] == "PASS"
                    else (
                        "High"
                        if result["status"] == "FAIL"
                        else "Review"
                    ),
                ),
                ("Decision", result["status"]),
            ],
        )

    # Grad-CAM visualization
    gradcam = st.session_state.get("latest_gradcam")

    if (
        result["predicted_class"] == "defective"
        and gradcam is not None
    ):

        section_label("Model Attention")

        gradcam_cols = st.columns(2)

        with gradcam_cols[0]:

            st.image(
                original_image,
                caption="Original image",
                use_container_width=True,
            )

        with gradcam_cols[1]:

            st.image(
                gradcam["overlay"],
                caption="Grad-CAM model attention",
                use_container_width=True,
            )

        st.caption(
            "Grad-CAM highlights model attention, not verified defect "
            "segmentation or ground-truth defect boundaries."
        )

    else:

        st.info(
            "The model did not predict a defect. "
            "Grad-CAM attention visualization is not generated."
        )

    st.divider()

    save_key = (
        f"{result['filename']}|"
        f"{result['predicted_class']}|"
        f"{result['confidence']:.12f}|"
        f"{result['status']}"
    )

    if st.session_state.get("saved_inspection_key") == save_key:

        st.success(
            "This inspection record is already saved."
        )

    else:

        if st.button(
            "Save Inspection",
            type="primary",
            key="save_live_inspection",
        ):

            try:

                inspection_id = save_inspection(
                    filename=result["filename"],
                    predicted_class=result["predicted_class"],
                    confidence=result["confidence"],
                    status=result["status"],
                    defective_probability=float(
                        result["probabilities"][0]
                    ),
                    non_defective_probability=float(
                        result["probabilities"][1]
                    ),
                )

                st.session_state["saved_inspection_key"] = save_key

                st.success(
                    f"Inspection #{inspection_id} saved successfully."
                )

            except Exception as error:

                st.error(
                    f"Unable to save inspection: {error}"
                )

    st.markdown(
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 3 - INSPECTION HISTORY
# ============================================================

def inspection_history():

    page_header(
        "INSPECTION RECORDS",
        "Inspection History",
        model_ready=model_ready,
    )

    history = get_inspection_history()
    summary = get_inspection_summary()

    total = summary["total_inspections"] or 0

    metric_cols = st.columns(3)

    history_items = [
        (
            "Saved Records",
            total,
            "Newest records first",
            "▦",
            "#5B5BF0",
        ),
        (
            "Defective",
            summary["defective_count"] or 0,
            "Predicted defective",
            "!",
            "#EF4444",
        ),
        (
            "Needs Review",
            summary["review_count"] or 0,
            "Below confidence threshold",
            "?",
            "#F59E0B",
        ),
    ]

    for col, item in zip(metric_cols, history_items):

        with col:
            kpi_card(*item)

    if not history:

        empty_state_card(
            "No inspection records yet",
            "Complete and save an inspection to populate history.",
        )

        return

    history_df = pd.DataFrame(history)

    filter_cols = st.columns([2, 1, 1])

    with filter_cols[0]:

        search_text = st.text_input(
            "Search filename",
            key="history_search",
        )

    with filter_cols[1]:

        status_filter = st.selectbox(
            "Status",
            ["All", "PASS", "FAIL", "REVIEW"],
            key="history_status",
        )

    with filter_cols[2]:

        class_filter = st.selectbox(
            "Predicted class",
            ["All", "defective", "non_defective"],
            key="history_class",
        )

    filtered_df = history_df.copy()

    if search_text:

        filtered_df = filtered_df[
            filtered_df["filename"].astype(str).str.contains(
                search_text,
                case=False,
                na=False,
            )
        ]

    if status_filter != "All":

        filtered_df = filtered_df[
            filtered_df["status"].astype(str) == status_filter
        ]

    if class_filter != "All":

        filtered_df = filtered_df[
            filtered_df["predicted_class"].astype(str) == class_filter
        ]

    display_df = filtered_df[
        [
            "inspection_id",
            "inspection_time",
            "filename",
            "predicted_class",
            "confidence",
            "status",
        ]
    ].copy()

    display_df["predicted_class"] = (
        display_df["predicted_class"]
        .str.replace("_", " ")
        .str.title()
    )

    display_df["confidence"] = (
        display_df["confidence"] * 100
    ).map(
        lambda value: f"{value:.2f}%"
    )

    display_df = display_df.rename(
        columns={
            "inspection_id": "ID",
            "inspection_time": "Time",
            "filename": "Filename",
            "predicted_class": "Prediction",
            "confidence": "Confidence",
            "status": "Status",
        }
    )

    st.divider()

    if display_df.empty:

        st.info(
            "No records match the selected filters."
        )

    else:

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Filtered History (CSV)",
        data=csv_data,
        file_name="inspection_history.csv",
        mime="text/csv",
        key="history_csv",
        type="secondary",
    )


# ============================================================
# PAGE 4 - ANALYTICS
# ============================================================

def analytics():

    page_header(
        "LIVE INSPECTION DATA",
        "Analytics",
        model_ready=model_ready,
    )

    banner_card(
        "Live SQLite Analytics",
        "Operational records only • Separate from test-set model evaluation",
        "LIVE DATA",
        icon="L",
        tag="SQLite",
    )

    history = get_inspection_history()
    summary = get_inspection_summary()

    total = summary["total_inspections"] or 0

    if not history:

        empty_state_card(
            "No live inspection data",
            "Save records from Live Inspection to populate Analytics.",
        )

        return

    defective = summary["defective_count"] or 0
    non_defective = summary["non_defective_count"] or 0
    review = summary["review_count"] or 0

    defect_rate = (
        defective / total * 100
        if total
        else 0
    )

    metric_cols = st.columns(4)

    analytics_items = [
        (
            "Total Inspections",
            total,
            "Saved records",
            "▦",
            "#5B5BF0",
        ),
        (
            "Defect Rate",
            f"{defect_rate:.2f}%",
            "Defective share",
            "%",
            "#14B8D4",
        ),
        (
            "Defective",
            defective,
            "Predicted defective",
            "!",
            "#EF4444",
        ),
        (
            "Needs Review",
            review,
            "Below threshold",
            "?",
            "#F59E0B",
        ),
    ]

    for col, item in zip(metric_cols, analytics_items):

        with col:
            kpi_card(*item)

    status_df = pd.DataFrame({
        "Status": ["PASS", "FAIL", "REVIEW"],
        "Count": [
            sum(record["status"] == "PASS" for record in history),
            sum(record["status"] == "FAIL" for record in history),
            sum(record["status"] == "REVIEW" for record in history),
        ],
    })

    class_df = pd.DataFrame({
        "Predicted Class": [
            "Defective",
            "Non-Defective",
        ],
        "Count": [
            defective,
            non_defective,
        ],
    })

    status_chart = (
        alt.Chart(status_df)
        .mark_bar(
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5,
        )
        .encode(
            x=alt.X("Status:N", title=None),
            y=alt.Y(
                "Count:Q",
                title="Inspections",
                scale=alt.Scale(
                    domain=[
                        0,
                        max(1, int(status_df["Count"].max())),
                    ]
                ),
            ),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["PASS", "FAIL", "REVIEW"],
                    range=["#218739", "#C83C43", "#B7791F"],
                ),
                legend=None,
            ),
        )
        .properties(height=220)
    )

    class_chart = (
        alt.Chart(class_df)
        .mark_bar(
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5,
        )
        .encode(
            x=alt.X("Predicted Class:N", title=None),
            y=alt.Y(
                "Count:Q",
                title="Inspections",
                scale=alt.Scale(
                    domain=[
                        0,
                        max(1, int(class_df["Count"].max())),
                    ]
                ),
            ),
            color=alt.Color(
                "Predicted Class:N",
                scale=alt.Scale(
                    domain=[
                        "Defective",
                        "Non-Defective",
                    ],
                    range=["#C83C43", "#2374AB"],
                ),
                legend=None,
            ),
        )
        .properties(height=220)
    )

    chart_cols = st.columns(2)

    with chart_cols[0]:

        st.subheader("Status Distribution")

        st.altair_chart(
            status_chart,
            use_container_width=True,
        )

    with chart_cols[1]:

        st.subheader("Predicted Class Distribution")

        st.altair_chart(
            class_chart,
            use_container_width=True,
        )

    history_df = pd.DataFrame(history)

    history_df["inspection_time"] = pd.to_datetime(
        history_df["inspection_time"],
        errors="coerce",
    )

    history_df = history_df.dropna(
        subset=["inspection_time"]
    )

    st.divider()

    activity_col, confidence_col = st.columns(2)

    with activity_col:

        st.subheader("Activity Over Time")

        if not history_df.empty:

            activity_df = (
                history_df
                .assign(
                    Date=history_df["inspection_time"].dt.date
                )
                .groupby("Date", as_index=False)
                .size()
                .rename(
                    columns={"size": "Inspections"}
                )
            )

            activity_chart = (
                alt.Chart(activity_df)
                .mark_line(
                    point=True,
                    color="#2374AB",
                )
                .encode(
                    x=alt.X(
                        "Date:T",
                        title="Date",
                        scale=alt.Scale(
                            domain=[
                                activity_df["Date"].min(),
                                activity_df["Date"].max(),
                            ]
                        ),
                    ),
                    y=alt.Y(
                        "Inspections:Q",
                        title="Inspections",
                        scale=alt.Scale(
                            domain=[
                                0,
                                max(
                                    1,
                                    int(activity_df["Inspections"].max()),
                                ),
                            ]
                        ),
                    ),
                )
                .properties(height=220)
            )

            st.altair_chart(
                activity_chart,
                use_container_width=True,
            )

        else:

            st.info(
                "Inspection timestamps are not available."
            )

    with confidence_col:

        st.subheader("Confidence Distribution")

        confidence_df = history_df[
            ["confidence"]
        ].copy()

        confidence_df["Confidence"] = (
            confidence_df["confidence"] * 100
        )

        confidence_chart = (
            alt.Chart(confidence_df)
            .mark_bar(color="#2374AB")
            .encode(
                x=alt.X(
                    "Confidence:Q",
                    bin=alt.Bin(maxbins=10),
                    title="Confidence (%)",
                    scale=alt.Scale(domain=[0, 100]),
                ),
                y=alt.Y(
                    "count()",
                    title="Inspections",
                ),
            )
            .properties(height=220)
        )

        st.altair_chart(
            confidence_chart,
            use_container_width=True,
        )


# ============================================================
# PAGE 5 - MODEL PERFORMANCE
# ============================================================

def model_performance():

    page_header(
        "TEST-SET EVALUATION",
        "Model Performance",
        model_ready=model_ready,
    )

    banner_card(
        "Test-set Evaluation",
        "Model reports and plots only • Not live inspection data",
        "Test Set",
        icon="MP",
        tag="715 images",
    )

    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    plots_dir = PROJECT_ROOT / "outputs" / "plots"

    final_metrics_path = (
        reports_dir / "final_metrics.csv"
    )

    if not final_metrics_path.exists():

        st.error(
            "Test-set metrics report not available: "
            f"{final_metrics_path.name}"
        )

        return

    try:

        metrics_df = pd.read_csv(
            final_metrics_path
        )

        metrics = metrics_df.iloc[0].to_dict()

    except Exception as error:

        st.error(
            f"Unable to load test-set metrics: {error}"
        )

        return

    metric_items = [
        (
            "Accuracy",
            metrics.get("accuracy"),
            "Test set",
        ),
        (
            "Precision",
            metrics.get("defect_precision"),
            "Defective class",
        ),
        (
            "Recall",
            metrics.get("defect_recall"),
            "Defective class",
        ),
        (
            "F1 Score",
            metrics.get("defect_f1_score"),
            "Defective class",
        ),
        (
            "ROC-AUC",
            metrics.get("roc_auc"),
            "Test set",
        ),
        (
            "Average Precision",
            metrics.get("average_precision"),
            "Test set",
        ),
    ]

    metric_cols = st.columns(3)

    for index, (label, value, caption) in enumerate(metric_items):

        with metric_cols[index % 3]:

            if value is None or pd.isna(value):

                kpi_card(
                    label,
                    "Not available",
                    caption,
                    "%",
                    "#8B95B5",
                )

            else:

                kpi_card(
                    label,
                    f"{float(value) * 100:.2f}%",
                    caption,
                    "%",
                    "#5B5BF0",
                )

    st.divider()

    plot_cols = st.columns(2)

    plot_items = [
        (
            plot_cols[0],
            "Confusion Matrix",
            plots_dir / "final_confusion_matrix.png",
        ),
        (
            plot_cols[1],
            "ROC Curve",
            plots_dir / "final_roc_curve.png",
        ),
    ]

    for column, title, plot_path in plot_items:

        with column:

            st.subheader(title)

            if plot_path.exists():

                st.image(
                    str(plot_path),
                    use_container_width=True,
                )

            else:

                st.info(
                    f"Plot not available: {plot_path.name}"
                )

    plot_cols = st.columns(2)

    plot_items = [
        (
            plot_cols[0],
            "Precision-Recall Curve",
            plots_dir / "precision_recall_curve.png",
        ),
        (
            plot_cols[1],
            "Threshold Analysis",
            plots_dir / "threshold_analysis.png",
        ),
    ]

    for column, title, plot_path in plot_items:

        with column:

            st.subheader(title)

            if plot_path.exists():

                st.image(
                    str(plot_path),
                    use_container_width=True,
                )

            else:

                st.info(
                    f"Plot not available: {plot_path.name}"
                )

    st.divider()

    st.subheader("Threshold Comparison")

    threshold_path = (
        reports_dir / "threshold_comparison.csv"
    )

    if threshold_path.exists():

        try:

            threshold_df = pd.read_csv(
                threshold_path
            )

            st.dataframe(
                threshold_df,
                use_container_width=True,
                hide_index=True,
            )

        except Exception as error:

            st.info(
                f"Threshold report could not be read: {error}"
            )

    else:

        st.info(
            f"Report not available: {threshold_path.name}"
        )

    st.divider()

    st.subheader("Robustness Results")

    robustness_path = (
        reports_dir / "robustness_test_results.csv"
    )

    robustness_plot = (
        plots_dir / "robustness_comparison.png"
    )

    if robustness_path.exists():

        try:

            robustness_df = pd.read_csv(
                robustness_path
            )

            st.dataframe(
                robustness_df,
                use_container_width=True,
                hide_index=True,
            )

        except Exception as error:

            st.info(
                f"Robustness report could not be read: {error}"
            )

    else:

        st.info(
            f"Report not available: {robustness_path.name}"
        )

    if robustness_plot.exists():

        st.image(
            str(robustness_plot),
            use_container_width=True,
        )

    else:

        st.caption(
            f"Plot not available: {robustness_plot.name}"
        )


# ============================================================
# PAGE 6 - EXPLAINABILITY
# ============================================================

def explainability():

    page_header(
        "MODEL EXPLAINABILITY",
        "Explainability",
        model_ready=model_ready,
    )

    banner_card(
        "Grad-CAM Attention Analysis",
        "Model attention visualization • Not verified defect segmentation",
        "Defective Only",
        icon="GC",
        tag="layer4",
    )

    explain_col, limit_col = st.columns([1.2, 1])

    with explain_col:

        st.subheader("What Grad-CAM Shows")

        st.markdown(
            """
            Grad-CAM uses the final convolutional block of the ResNet18 model
            to highlight image regions that influenced a defective prediction.
            Brighter regions indicate stronger model attention.
            """
        )

        st.markdown(
            """
            It can help a human operator review a prediction, but it does not
            identify a verified defect, exact defect boundary, or certified
            defect location.
            """
        )

    with limit_col:

        st.subheader("How to Interpret It")

        st.markdown(
            """
            - A highlight is model attention, not segmentation.
            - Thresholded contours are approximate visual regions.
            - The result must be reviewed by a human operator.
            - Grad-CAM is generated for defective predictions only.
            """
        )

    st.divider()

    st.subheader("Existing Failure-Case Images")

    failure_dir = (
        PROJECT_ROOT / "outputs" / "failure_cases"
    )

    failure_images = sorted(
        failure_dir.glob("false_negative_*.png")
    )

    if failure_images:

        image_cols = st.columns(
            min(3, len(failure_images))
        )

        for index, image_path in enumerate(failure_images[:3]):

            with image_cols[index]:

                st.image(
                    str(image_path),
                    caption=image_path.name,
                    use_container_width=True,
                )

    else:

        st.info(
            "No existing false-negative images are available "
            "in outputs/failure_cases."
        )

    st.divider()

    st.subheader("Limitations")

    st.warning(
        "Grad-CAM is not verified defect segmentation. "
        "Strong test-set performance does not establish performance across "
        "all cameras, lighting conditions, products, or factory environments."
    )


# ============================================================
# PAGE 7 - ABOUT THE SYSTEM
# ============================================================

def about():

    page_header(
        "SYSTEM INFORMATION",
        "About the System",
        model_ready=model_ready,
    )

    banner_card(
        "MX01 Industrial Visual Inspection",
        "Casting product classification prototype • Human review required",
        "Prototype",
        icon="MX",
        tag="CPU",
    )

    left_col, right_col = st.columns([1.2, 1])

    with left_col:

        st.subheader("Problem Statement")

        st.markdown(
            """
            The system classifies casting product images as
            **Defective** or **Non-Defective** and assigns one of:
            **PASS**, **FAIL**, or **REVIEW** for operator review.
            """
        )

        st.subheader("Inspection Workflow")

        st.markdown(
            """
            1. Upload a casting product image.
            2. Resize and normalize the image using the existing model pipeline.
            3. Run ResNet18 inference and classify the image.
            4. Apply the configured confidence threshold.
            5. Generate Grad-CAM only for defective predictions.
            6. Optionally save the inspection to SQLite.
            """
        )

    with right_col:

        st.subheader("Model and Dataset")

        st.markdown(
            """
            - Architecture: ResNet18 transfer learning
            - Execution: CPU
            - Input size: 224 x 224
            - Training: 5,638 images
            - Validation: 995 images
            - Test: 715 images
            """
        )

        st.markdown(
            """
            **Tech stack:** PyTorch, Torchvision, OpenCV, NumPy, Pandas,
            Scikit-learn, Altair, Streamlit, and SQLite.
            """
        )

    st.divider()

    st.subheader("Limitations")

    st.markdown(
        """
        - Performance is based on the available casting image dataset.
        - Results may change with different cameras, lighting, products,
          environments, and factory conditions.
        - Grad-CAM is model-attention visualization, not verified segmentation.
        - Human review is required for inspection decisions.
        - This prototype is not presented as an autonomous, production-certified
          quality-control system.
        """
    )

    model_card = (
        PROJECT_ROOT
        / "outputs"
        / "reports"
        / "MX01_Model_Card.md"
    )

    if model_card.exists():

        with st.expander("View Model Card"):

            st.markdown(
                model_card.read_text(
                    encoding="utf-8"
                )
            )

    else:

        st.info(
            "Model card not available."
        )


# ============================================================
# NAVIGATION CONFIGURATION
# ============================================================

overview_page = st.Page(
    overview,
    title="Overview",
    icon=":material/dashboard:",
    url_path="overview",
)

live_inspection_page = st.Page(
    live_inspection,
    title="Live Inspection",
    icon=":material/search:",
    url_path="live-inspection",
)

history_page = st.Page(
    inspection_history,
    title="Inspection History",
    icon=":material/history:",
    url_path="history",
)

analytics_page = st.Page(
    analytics,
    title="Analytics",
    icon=":material/analytics:",
    url_path="analytics",
)

model_performance_page = st.Page(
    model_performance,
    title="Model Performance",
    icon=":material/insights:",
    url_path="model-performance",
)

explainability_page = st.Page(
    explainability,
    title="Explainability",
    icon=":material/visibility:",
    url_path="explainability",
)

about_page = st.Page(
    about,
    title="About the System",
    icon=":material/info:",
    url_path="about",
)


pages = {
    "WORKSPACE": [
        overview_page,
        live_inspection_page,
    ],
    "INSIGHTS": [
        history_page,
        analytics_page,
        model_performance_page,
        explainability_page,
    ],
    "SYSTEM": [
        about_page,
    ],
}


# ============================================================
# SYSTEM HEALTH CHECK
# ============================================================

model_ready = False
db_ready = False

model_error = None
database_error = None

try:

    load_model()
    model_ready = True

except Exception as error:

    model_ready = False
    model_error = str(error)

try:

    get_inspection_history()
    db_ready = True

except Exception as error:

    db_ready = False
    database_error = str(error)


# ============================================================
# SIDEBAR SYSTEM STATUS
# ============================================================

system_online = model_ready and db_ready

st.sidebar.markdown(
    f"""
    <div class="mx-sidebar-status">
      <div style="font-size:12px;font-weight:700;color:#EAF0FF;">
        <span class="dot" style="background:{'#22C55E' if system_online else '#EF4444'}"></span>
        {'System Online' if system_online else 'System Issue'}
      </div>

      <div style="font-size:10px;color:#8B95B5;margin-top:7px;">
        PyTorch • ResNet18 • SQLite
      </div>

      <div style="font-size:9px;color:#8B95B5;margin-top:5px;">
        Model {'ready' if model_ready else 'not loaded'}
        • DB {'reachable' if db_ready else 'unreachable'}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_ready and model_error:

    with st.sidebar.expander("Model loading details"):

        st.error(model_error)

if not db_ready and database_error:

    with st.sidebar.expander("Database details"):

        st.error(database_error)


# ============================================================
# RUN SELECTED PAGE
# ============================================================

selected_page = st.navigation(pages)
selected_page.run()
