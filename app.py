
import os
import textwrap
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OralCare | Oral Screening",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MODEL FILES ARE IN THE ROOT GITHUB DIRECTORY

CANCER_MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNet_B0_Oral_Cancer.pth"
)

INTRAORAL_MODEL_PATH = os.path.join(
    BASE_DIR,
    "EfficientNet_B0_Intraoral.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CANCER_CLASSES = [
    "Cancer",
    "Non-Cancer"
]

INTRAORAL_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcers",
    "Tooth_Discoloration"
]

# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "cancer_result" not in st.session_state:
    st.session_state.cancer_result = None

if "intraoral_result" not in st.session_state:
    st.session_state.intraoral_result = None

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f9f8;
    color: #173c3c;
}

header[data-testid="stHeader"] {
    background: transparent;
}

footer {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* HEADER */

.oralcare-header {
    display: flex;
    align-items: center;
    min-height: 70px;
    padding: 8px 5px;
    overflow: visible;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    color: #123c45;
    white-space: nowrap;
    line-height: 1.4;
}

.brand span {
    color: #07866e;
}

/* NAVIGATION BUTTONS */

.stButton > button {
    background: #07866e !important;
    color: #ffffff !important;
    border: 1px solid #07866e !important;
    border-radius: 9px !important;
    min-height: 44px;
    font-weight: 700 !important;
    transition: 0.2s ease;
}

.stButton > button p,
.stButton > button span {
    color: #ffffff !important;
}

.stButton > button:hover {
    background: #056b58 !important;
    border-color: #056b58 !important;
    color: #ffffff !important;
}

.stButton > button:disabled {
    background: #a9c8c0 !important;
    color: #ffffff !important;
    border-color: #a9c8c0 !important;
}

/* HERO SECTION */

.hero {
    background:
        linear-gradient(
            90deg,
            rgba(5, 47, 52, 0.94),
            rgba(5, 47, 52, 0.62)
        ),
        url("https://images.unsplash.com/photo-1606811971618-4486d14f3f99?auto=format&fit=crop&w=1800&q=85");

    background-size: cover;
    background-position: center;
    border-radius: 20px;
    padding: 75px 55px;
    min-height: 390px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    margin-bottom: 35px;
    overflow: hidden;
}

.hero h1 {
    font-family: 'Manrope', sans-serif;
    font-size: 43px;
    font-weight: 800;
    color: #ffffff !important;
    max-width: 700px;
    line-height: 1.2;
    margin: 0 0 20px 0;
}

.hero p {
    color: #ffffff !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 17px !important;
    font-weight: 400 !important;
    max-width: 650px;
    line-height: 1.8 !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    white-space: normal !important;
    box-shadow: none !important;
}

/* SECTION HEADINGS */

.section-heading {
    font-family: 'Manrope', sans-serif;
    color: #123c45;
    font-size: 29px;
    font-weight: 800;
    margin-bottom: 8px;
}

.section-subtitle {
    color: #627a78;
    font-size: 15px;
    margin-bottom: 25px;
}

/* INFORMATION CARDS */

.info-card {
    background: #ffffff;
    border: 1px solid #e1ece8;
    border-radius: 15px;
    padding: 24px;
    min-height: 145px;
}

.info-card h3 {
    color: #087c68;
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
}

.info-card p {
    color: #637976;
    font-size: 14px;
    line-height: 1.7;
}

/* RESULT CARDS */

.result-card {
    background: #ffffff;
    border: 1px solid #e1ece8;
    border-radius: 16px;
    padding: 25px;
    margin-top: 15px;
}

.result-title {
    font-size: 25px;
    font-weight: 800;
    color: #123c45;
}

/* PROGRESS BAR */

.stProgress > div > div > div > div {
    background-color: #07866e;
}

/* IMAGE UPLOADER */

[data-testid="stFileUploader"] {
    background: #ffffff;
    border-radius: 12px;
    padding: 12px;
    border: 1px dashed #9bbdb3;
}

/* FOOTER */

.footer-note {
    text-align: center;
    color: #82938f;
    font-size: 12px;
    margin-top: 45px;
}

/* RESPONSIVE DESIGN */

@media (max-width: 700px) {

    .hero {
        padding: 40px 25px;
        min-height: 320px;
    }

    .hero h1 {
        font-size: 32px;
    }

    .hero p {
        font-size: 15px !important;
    }

    .brand {
        font-size: 25px;
    }
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# IMAGE TRANSFORMATION
# =====================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_model(model_path, num_classes):

    if not os.path.exists(model_path):
        return None

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes
    )

    try:

        try:
            checkpoint = torch.load(
                model_path,
                map_location=DEVICE,
                weights_only=True
            )

        except TypeError:
            checkpoint = torch.load(
                model_path,
                map_location=DEVICE
            )

        if isinstance(checkpoint, dict):

            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]

            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]

            else:
                state_dict = checkpoint

        else:
            state_dict = checkpoint

        # Handle checkpoints saved using DataParallel
        if all(key.startswith("module.") for key in state_dict):
            state_dict = {
                key.replace("module.", "", 1): value
                for key, value in state_dict.items()
            }

        model.load_state_dict(state_dict)

        model.to(DEVICE)
        model.eval()

        return model

    except Exception as error:

        st.error(f"Model loading error: {error}")
        return None

# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_image(model, image, class_names):

    image = image.convert("RGB")

    image_tensor = transform(
        image
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )[0]

    predicted_index = torch.argmax(
        probabilities
    ).item()

    return {
        "class": class_names[predicted_index],

        "confidence": probabilities[
            predicted_index
        ].item(),

        "probabilities": {
            class_names[i]: probabilities[i].item()
            for i in range(len(class_names))
        }
    }

# =====================================================
# HEADER AND NAVIGATION
# =====================================================

header_left, header_right = st.columns(
    [1, 2],
    gap="medium"
)

with header_left:

    st.markdown("""
<div class="oralcare-header">
    <div class="brand">OralCare<span>.</span></div>
</div>
""", unsafe_allow_html=True)

with header_right:

    nav1, nav2, nav3 = st.columns(3)

    with nav1:

        if st.button(
            "Home",
            use_container_width=True
        ):
            st.session_state.page = "Home"
            st.rerun()

    with nav2:

        if st.button(
            "Oral Cancer Screening",
            use_container_width=True
        ):
            st.session_state.page = "Oral Cancer Screening"
            st.rerun()

    with nav3:

        allowed = (
            st.session_state.cancer_result is not None
            and st.session_state.cancer_result["class"] == "Non-Cancer"
        )

        if st.button(
            "Intraoral Screening",
            use_container_width=True,
            disabled=not allowed
        ):
            st.session_state.page = "Intraoral Screening"
            st.rerun()

st.divider()

# =====================================================
# HOME PAGE
# =====================================================

def home_page():

    # IMPORTANT:
    # HTML starts at the LEFT EDGE.
    # textwrap.dedent prevents HTML from becoming a code block.

    hero_html = """
<div class="hero">
    <h1>Better awareness.<br>Healthier smiles.</h1>
    <p>
        A digital oral screening platform for reviewing
        oral images and supporting early awareness of
        oral health conditions.
    </p>
</div>
"""

    st.markdown(
        textwrap.dedent(hero_html),
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-heading">Welcome to OralCare</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Choose a screening service to continue.</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(
        2,
        gap="large"
    )

    with col1:

        st.markdown("""
<div class="info-card">
    <h3>Oral Cancer Screening</h3>
    <p>
        Upload an oral image to review the
        Cancer or Non-Cancer classification result.
    </p>
</div>
""", unsafe_allow_html=True)

        if st.button(
            "Start Oral Cancer Screening",
            key="home_cancer",
            use_container_width=True
        ):

            st.session_state.page = "Oral Cancer Screening"
            st.rerun()

    with col2:

        st.markdown("""
<div class="info-card">
    <h3>Intraoral Disease Screening</h3>
    <p>
        Review six intraoral image categories
        after completing the initial screening.
    </p>
</div>
""", unsafe_allow_html=True)

        allowed = (
            st.session_state.cancer_result is not None
            and st.session_state.cancer_result["class"] == "Non-Cancer"
        )

        if st.button(
            "Continue to Intraoral Screening",
            key="home_intraoral",
            disabled=not allowed,
            use_container_width=True
        ):

            st.session_state.page = "Intraoral Screening"
            st.rerun()

# =====================================================
# ORAL CANCER SCREENING
# =====================================================

def cancer_page():

    st.markdown(
        '<div class="section-heading">Oral Cancer Screening</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Upload a clear intraoral image for screening.</div>',
        unsafe_allow_html=True
    )

    model = load_model(
        CANCER_MODEL_PATH,
        2
    )

    if model is None:

        st.error(
            "Cancer model not found. Check the root directory "
            "and checkpoint filename."
        )

        return

    left, right = st.columns(
        2,
        gap="large"
    )

    with left:

        st.markdown("### Upload Image")

        uploaded = st.file_uploader(
            "Choose an oral image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        if uploaded is not None:

            image = Image.open(
                uploaded
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Oral Image",
                use_container_width=True
            )

            if st.button(
                "Predict Result",
                key="cancer_predict",
                use_container_width=True
            ):

                result = predict_image(
                    model,
                    image,
                    CANCER_CLASSES
                )

                st.session_state.cancer_result = result
                st.session_state.intraoral_result = None

                st.rerun()

    with right:

        st.markdown("### Screening Result")

        result = st.session_state.cancer_result

        if result is None:

            st.markdown("""
<div class="result-card">
    <div class="result-title">Awaiting Image</div>
    <p>Upload an image and select Predict Result to view the result.</p>
</div>
""", unsafe_allow_html=True)

        else:

            prediction = result["class"]

            confidence = (
                result["confidence"] * 100
            )

            st.markdown("""
<div class="result-card">
    <div class="result-title">Classification Result</div>
</div>
""", unsafe_allow_html=True)

            if prediction == "Cancer":

                st.error("Cancer")

                st.metric(
                    "Model Score",
                    f"{confidence:.2f}%"
                )

                st.markdown("### Referral Decision")

                st.error(
                    "Referral (OPD / Suspected Cancer)"
                )

                st.warning(
                    "Please seek prompt assessment by a qualified "
                    "dental or medical professional."
                )

            else:

                st.success("Non-Cancer")

                st.metric(
                    "Model Score",
                    f"{confidence:.2f}%"
                )

                st.markdown("### Referral Decision")

                st.success(
                    "Non Referral (Healthy / Benign)"
                )

                st.info(
                    "This screening result does not rule out disease. "
                    "Consult a dental professional if you have symptoms "
                    "or concerns."
                )

                if st.button(
                    "Continue to Intraoral Screening",
                    key="continue_intraoral",
                    use_container_width=True
                ):

                    st.session_state.page = "Intraoral Screening"
                    st.rerun()

            st.markdown("### Prediction Breakdown")

            for class_name, score in result["probabilities"].items():

                st.write(
                    f"{class_name}: {score * 100:.2f}%"
                )

                st.progress(
                    float(score)
                )

# =====================================================
# INTRAORAL DISEASE SCREENING
# =====================================================

def intraoral_page():

    cancer_result = st.session_state.cancer_result

    if (
        cancer_result is None
        or cancer_result["class"] != "Non-Cancer"
    ):

        st.warning(
            "Please complete Oral Cancer Screening first. "
            "Intraoral Screening is available after a Non-Cancer result."
        )

        if st.button(
            "Go to Oral Cancer Screening"
        ):

            st.session_state.page = "Oral Cancer Screening"
            st.rerun()

        return

    st.markdown(
        '<div class="section-heading">Intraoral Disease Screening</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Upload an intraoral image to review its classification.</div>',
        unsafe_allow_html=True
    )

    model = load_model(
        INTRAORAL_MODEL_PATH,
        6
    )

    if model is None:

        st.error(
            "Intraoral model not found. Check the root directory "
            "and checkpoint filename."
        )

        return

    left, right = st.columns(
        2,
        gap="large"
    )

    with left:

        st.markdown("### Upload Image")

        uploaded = st.file_uploader(
            "Choose an intraoral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        if uploaded is not None:

            image = Image.open(
                uploaded
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Intraoral Image",
                use_container_width=True
            )

            if st.button(
                "Classify Intraoral Image",
                key="intraoral_predict",
                use_container_width=True
            ):

                prediction = predict_image(
                    model,
                    image,
                    INTRAORAL_CLASSES
                )

                st.session_state.intraoral_result = prediction

                st.rerun()

    with right:

        st.markdown("### Screening Result")

        prediction = st.session_state.intraoral_result

        if prediction is None:

            st.markdown("""
<div class="result-card">
    <div class="result-title">Awaiting Image</div>
    <p>Upload an image and select Classify Intraoral Image.</p>
</div>
""", unsafe_allow_html=True)

        else:

            st.markdown("""
<div class="result-card">
    <div class="result-title">Classification Result</div>
</div>
""", unsafe_allow_html=True)

            st.success(
                prediction["class"].replace("_", " ")
            )

            st.metric(
                "Model Score",
                f"{prediction['confidence'] * 100:.2f}%"
            )

            st.markdown(
                "### Class-wise Prediction Breakdown"
            )

            for class_name, score in prediction["probabilities"].items():

                display_name = class_name.replace(
                    "_", " "
                )

                st.write(
                    f"{display_name}: {score * 100:.2f}%"
                )

                st.progress(
                    float(score)
                )

            st.info(
                "This classification is for screening support only. "
                "It is not a confirmed clinical diagnosis."
            )

# =====================================================
# PAGE ROUTING
# =====================================================

if st.session_state.page == "Home":

    home_page()

elif st.session_state.page == "Oral Cancer Screening":

    cancer_page()

elif st.session_state.page == "Intraoral Screening":

    intraoral_page()

# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer-note">
    OralCare | Oral Screening Platform<br>
    Screening results are not a substitute for professional diagnosis.
</div>
""", unsafe_allow_html=True)
