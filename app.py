
import os
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OralCare | Dental Health",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
ASSET_DIR = os.path.join(BASE_DIR, "assets")

CANCER_PATH = os.path.join(
    MODEL_DIR, "EfficientNet_B0_Oral_Cancer.pth"
)

INTRAORAL_PATH = os.path.join(
    MODEL_DIR, "EfficientNet_B0_Intraoral.pth"
)

HERO_IMAGE = os.path.join(ASSET_DIR, "dental_hero.jpg")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CANCER_CLASSES = ["Cancer", "Non-Cancer"]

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

defaults = {
    "page": "Home",
    "cancer_result": None,
    "intraoral_result": None,
    "cancer_hash": None,
    "intraoral_hash": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================================
# CSS - PREMIUM DENTAL WEBSITE
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f8faf9;
    color: #173e39;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    color: #163f39;
    font-weight: 800;
}

p {
    color: #687a75;
    line-height: 1.7;
}

/* BRAND */

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-icon {
    background: #e5f3ef;
    width: 48px;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 14px;
    font-size: 25px;
}

.brand-name {
    font-family: Manrope;
    font-size: 25px;
    font-weight: 800;
    color: #145b50;
}

.brand-caption {
    color: #899792;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

/* HERO */

.hero {
    background:
        linear-gradient(90deg,
        rgba(9, 54, 48, 0.96) 0%,
        rgba(13, 79, 68, 0.85) 48%,
        rgba(13, 79, 68, 0.15) 100%),
        url("https://images.unsplash.com/photo-1606811971618-4486d14f3f99?auto=format&fit=crop&w=1800&q=85");

    background-size: cover;
    background-position: center;
    min-height: 420px;
    border-radius: 25px;
    padding: 70px 55px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    margin: 22px 0 35px;
}

.hero-label {
    color: #a9ded0;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 800;
}

.hero h1 {
    color: white;
    font-size: 48px;
    line-height: 1.18;
    max-width: 650px;
    margin: 15px 0;
}

.hero p {
    color: #e0efeb;
    font-size: 16px;
    max-width: 530px;
}

.hero-tag {
    color: #dff3ed;
    border: 1px solid #8bc2b4;
    border-radius: 30px;
    padding: 9px 17px;
    width: fit-content;
    font-size: 12px;
    margin-top: 15px;
}

/* NAVIGATION */

div[data-testid="stHorizontalBlock"] {
    gap: 14px;
}

.nav-divider {
    height: 1px;
    background: #e5ece9;
    margin: 17px 0 24px;
}

/* CARDS */

.service-card {
    background: white;
    border: 1px solid #e4ece8;
    border-radius: 20px;
    padding: 27px;
    min-height: 220px;
    margin-bottom: 15px;
    box-shadow: 0 5px 20px rgba(21, 66, 56, 0.035);
}

.service-number {
    color: #178476;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.service-card h3 {
    font-size: 22px;
    margin-top: 14px;
}

.service-icon {
    font-size: 30px;
}

/* SCREENING */

.page-label {
    color: #178476;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.page-description {
    color: #7b8b86;
    margin-bottom: 25px;
}

.upload-card {
    background: white;
    border: 1px solid #e4ece8;
    border-radius: 20px;
    padding: 25px;
    min-height: 300px;
    box-shadow: 0 5px 20px rgba(21, 66, 56, 0.035);
}

.result-card {
    background: white;
    border: 1px solid #e4ece8;
    border-radius: 20px;
    padding: 25px;
    min-height: 200px;
    box-shadow: 0 5px 20px rgba(21, 66, 56, 0.035);
}

.result-label {
    color: #84928d;
    font-size: 11px;
    letter-spacing: 1.5px;
    font-weight: 800;
}

.result-name {
    color: #14776a;
    font-family: Manrope;
    font-size: 30px;
    font-weight: 800;
    margin-top: 12px;
}

.score-box {
    background: #edf7f3;
    border-radius: 14px;
    padding: 15px;
    margin-top: 18px;
}

.score-title {
    font-size: 11px;
    color: #71847d;
    font-weight: 700;
}

.score-value {
    color: #13786a;
    font-family: Manrope;
    font-size: 27px;
    font-weight: 800;
}

/* UPLOADER */

div[data-testid="stFileUploader"] {
    background: #f9fcfa;
    border: 1px dashed #9abeb3;
    border-radius: 15px;
    padding: 15px;
}

/* BUTTONS */

.stButton > button {
    background: #14796c;
    color: white;
    border: 1px solid #14796c;
    border-radius: 11px;
    min-height: 47px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #105c52;
    border-color: #105c52;
    color: white;
}

div[data-testid="stProgressBar"] > div > div {
    background: #168476;
}

/* FOOTER */

.footer {
    text-align: center;
    border-top: 1px solid #e5ece9;
    margin-top: 45px;
    padding: 25px;
    color: #899791;
    font-size: 12px;
}

@media(max-width: 768px) {
    .hero {
        padding: 35px 24px;
        min-height: 340px;
    }

    .hero h1 {
        font-size: 32px;
    }
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# IMAGE PREPROCESSING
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

def read_checkpoint(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model not found: {path}")

    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def extract_weights(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def build_model(path, count):
    checkpoint = read_checkpoint(path)

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        count
    )

    model.load_state_dict(extract_weights(checkpoint))
    model.to(DEVICE)
    model.eval()

    return model, checkpoint


@st.cache_resource
def load_cancer_model():
    model, checkpoint = build_model(CANCER_PATH, 2)

    classes = CANCER_CLASSES

    if isinstance(checkpoint, dict):
        mapping = (
            checkpoint.get("class_mapping")
            or checkpoint.get("class_to_idx")
        )

        if isinstance(mapping, dict):
            try:
                classes = [
                    name for name, index in sorted(
                        mapping.items(),
                        key=lambda item: int(item[1])
                    )
                ]
            except (TypeError, ValueError):
                classes = CANCER_CLASSES

    return model, classes


@st.cache_resource
def load_intraoral_model():
    model, checkpoint = build_model(INTRAORAL_PATH, 6)

    classes = INTRAORAL_CLASSES

    if isinstance(checkpoint, dict):
        saved = checkpoint.get("class_names")
        if isinstance(saved, list) and len(saved) == 6:
            classes = saved

    return model, classes

# =====================================================
# PREDICTION
# =====================================================

def predict(model, image):
    tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        scores = F.softmax(output, dim=1)[0]

    return scores.cpu().tolist()


def show_analysis(classes, scores):
    for name, score in zip(classes, scores):
        percentage = score * 100

        st.markdown(
            f"**{name.replace('_', ' ')}** · {percentage:.2f}%"
        )
        st.progress(float(score))


def get_hash(upload):
    import hashlib
    return hashlib.sha256(upload.getvalue()).hexdigest()

# =====================================================
# TOP HEADER
# =====================================================

st.markdown("""
<div class="brand">
    <div class="brand-icon">🦷</div>
    <div>
        <div class="brand-name">OralCare</div>
        <div class="brand-caption">YOUR ORAL HEALTH PARTNER</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.write("")

nav1, nav2, nav3 = st.columns([1, 1, 1])

with nav1:
    if st.button("⌂  Home", use_container_width=True):
        st.session_state.page = "Home"
        st.rerun()

with nav2:
    if st.button("  Oral Cancer Screening", use_container_width=True):
        st.session_state.page = "Cancer"
        st.rerun()

with nav3:
    if st.button("  Intraoral Screening", use_container_width=True):
        if (
            st.session_state.cancer_result
            and st.session_state.cancer_result["class"].lower() == "non-cancer"
        ):
            st.session_state.page = "Intraoral"
            st.rerun()
        else:
            st.warning("Complete the initial screening first.")

st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)

# =====================================================
# HOME PAGE
# =====================================================

def home_page():

    st.markdown("""
    <div class="hero">
        <div class="hero-label">WELCOME TO ORALCARE</div>
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
            Discover a smarter approach to oral health screening
            with AI-assisted intraoral image classification.
        </p>
        <div class="hero-tag">AI-ASSISTED ORAL IMAGE SCREENING</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="page-label">OUR SCREENING SERVICES</div>',
                unsafe_allow_html=True)

    st.title("Your oral health journey")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="service-card">
            <div class="service-number">01 · INITIAL SCREENING</div>
            <div class="service-icon">🦷</div>
            <h3>Oral Cancer Screening</h3>
            <p>
                AI-assisted classification of oral images into
                Cancer and Non-Cancer categories.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Start Oral Screening →", key="start_cancer",
                     use_container_width=True):
            st.session_state.page = "Cancer"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="service-card">
            <div class="service-number">02 · DISEASE CLASSIFICATION</div>
            <div class="service-icon">🔬</div>
            <h3>Intraoral Disease Screening</h3>
            <p>
                Six-class image classification covering Calculus,
                Caries, Gingivitis, Hypodontia, Mouth Ulcers
                and Tooth Discoloration.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Continue to Intraoral →", key="start_intraoral",
                     use_container_width=True):
            if (
                st.session_state.cancer_result
                and st.session_state.cancer_result["class"].lower() == "non-cancer"
            ):
                st.session_state.page = "Intraoral"
                st.rerun()
            else:
                st.warning("Complete the initial cancer screening first.")

    st.markdown("""
    <div class="footer">
        OralCare · Smart Oral Screening Platform<br>
        AI-assisted screening is not a medical diagnosis.
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# CANCER SCREENING
# =====================================================

def cancer_page():

    st.markdown('<div class="page-label">INITIAL SCREENING · STEP 01</div>',
                unsafe_allow_html=True)

    st.title("Oral Cancer Screening")
    st.markdown(
        '<div class="page-description">'
        'Upload a clear oral image to begin the classification process.'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        model, classes = load_cancer_model()
    except Exception as error:
        st.error(f"Unable to load cancer model: {error}")
        return

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown('<div class="upload-card">', unsafe_allow_html=True)
        st.subheader("Upload oral image")

        uploaded = st.file_uploader(
            "Choose JPG or PNG image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        if uploaded:
            current_hash = get_hash(uploaded)

            if current_hash != st.session_state.cancer_hash:
                st.session_state.cancer_hash = current_hash
                st.session_state.cancer_result = None

            image = Image.open(uploaded).convert("RGB")
            st.image(
                image,
                caption="Image preview",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="upload-card">', unsafe_allow_html=True)
        st.subheader("Screening analysis")

        if uploaded:
            if st.button(
                "Start Cancer Screening",
                use_container_width=True
            ):
                with st.spinner("Analysing image..."):
                    image = Image.open(uploaded).convert("RGB")
                    scores = predict(model, image)

                index = max(range(len(scores)), key=lambda i: scores[i])

                st.session_state.cancer_result = {
                    "class": classes[index],
                    "classes": classes,
                    "scores": scores,
                    "confidence": scores[index] * 100
                }

                st.rerun()

        result = st.session_state.cancer_result

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">PREDICTED CLASSIFICATION</div>
                    <div class="result-name">{result["class"]}</div>
                    <div class="score-box">
                        <div class="score-title">MODEL SCORE</div>
                        <div class="score-value">
                            {result["confidence"]:.2f}%
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("### Prediction breakdown")
            show_analysis(result["classes"], result["scores"])

            if result["class"].lower() == "cancer":
                st.error(
                    "The model classified this image as Cancer. "
                    "Prompt evaluation by a qualified dental or medical "
                    "professional is recommended."
                )

            elif result["class"].lower() == "non-cancer":
                st.success("Non-Cancer classification completed.")

                st.warning(
                    "This model result does not rule out oral cancer or "
                    "other disease. Seek professional evaluation when appropriate."
                )

                if st.button(
                    "Continue to Intraoral Screening →",
                    use_container_width=True
                ):
                    st.session_state.page = "Intraoral"
                    st.rerun()

        else:
            st.info("Upload an image to start screening.")

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        OralCare · AI-assisted screening, not a medical diagnosis.
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# INTRAORAL SCREENING
# =====================================================

def intraoral_page():

    if (
        not st.session_state.cancer_result
        or st.session_state.cancer_result["class"].lower() != "non-cancer"
    ):
        st.warning("Complete the initial screening first.")
        if st.button("Return to Cancer Screening"):
            st.session_state.page = "Cancer"
            st.rerun()
        return

    st.markdown('<div class="page-label">DISEASE CLASSIFICATION · STEP 02</div>',
                unsafe_allow_html=True)

    st.title("Intraoral Disease Classification")
    st.markdown(
        '<div class="page-description">'
        'Upload an intraoral image for six-class disease classification.'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        model, classes = load_intraoral_model()
    except Exception as error:
        st.error(f"Unable to load intraoral model: {error}")
        return

    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown('<div class="upload-card">', unsafe_allow_html=True)
        st.subheader("Upload intraoral image")

        uploaded = st.file_uploader(
            "Choose JPG or PNG image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        if uploaded:
            current_hash = get_hash(uploaded)

            if current_hash != st.session_state.intraoral_hash:
                st.session_state.intraoral_hash = current_hash
                st.session_state.intraoral_result = None

            image = Image.open(uploaded).convert("RGB")
            st.image(image, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="upload-card">', unsafe_allow_html=True)
        st.subheader("Disease classification")

        if uploaded:
            if st.button(
                "Predict Disease Result",
                use_container_width=True
            ):
                with st.spinner("Analysing intraoral image..."):
                    image = Image.open(uploaded).convert("RGB")
                    scores = predict(model, image)

                index = max(range(len(scores)), key=lambda i: scores[i])

                st.session_state.intraoral_result = {
                    "class": classes[index],
                    "classes": classes,
                    "scores": scores,
                    "confidence": scores[index] * 100
                }

                st.rerun()

        result = st.session_state.intraoral_result

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">PREDICTED DISEASE CATEGORY</div>
                    <div class="result-name">
                        {result["class"].replace("_", " ")}
                    </div>
                    <div class="score-box">
                        <div class="score-title">MODEL SCORE</div>
                        <div class="score-value">
                            {result["confidence"]:.2f}%
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("### Classification breakdown")
            show_analysis(result["classes"], result["scores"])

            st.info(
                "AI-assisted classification only. A qualified dental "
                "professional must confirm any diagnosis."
            )

        else:
            st.info("Upload an image to start classification.")

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        OralCare · Intraoral Disease Classification
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# MAIN ROUTING
# =====================================================

if st.session_state.page == "Home":
    home_page()

elif st.session_state.page == "Cancer":
    cancer_page()

elif st.session_state.page == "Intraoral":
    intraoral_page()

else:
    st.session_state.page = "Home"
    home_page()
