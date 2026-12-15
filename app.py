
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
    page_title="OralCare | Smart Oral Screening",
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

HERO_PATH = os.path.join(ASSET_DIR, "dental_hero.jpg")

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
    "cancer_image_hash": None,
    "intraoral_image_hash": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================================
# CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f8f7;
    color: #163d38;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    color: #153d39;
    font-weight: 800;
}

p {
    color: #657773;
    line-height: 1.7;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
}

.brand-icon {
    background: #e0f1ec;
    border-radius: 13px;
    padding: 9px 13px;
    font-size: 25px;
}

.brand-name {
    font-size: 25px;
    font-weight: 800;
    color: #124c43;
    font-family: Manrope;
}

.brand-caption {
    color: #83928e;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero {
    background: linear-gradient(100deg, #0d3934 0%, #176b60 100%);
    border-radius: 24px;
    padding: 55px 48px;
    color: white;
    margin: 20px 0 30px;
    min-height: 290px;
}

.hero h1 {
    color: white;
    font-size: 44px;
    line-height: 1.2;
    margin: 10px 0;
}

.hero p {
    color: #d6e9e4;
    font-size: 16px;
    max-width: 590px;
}

.eyebrow {
    color: #a9d9cd;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 800;
}

.hero-tag {
    display: inline-block;
    border: 1px solid #78b7a8;
    padding: 7px 13px;
    border-radius: 30px;
    color: #e0f3ed;
    font-size: 12px;
    margin-top: 10px;
}

.section-kicker {
    color: #168477;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-description {
    color: #788984;
    margin-top: -8px;
    margin-bottom: 25px;
}

.panel {
    background: white;
    border: 1px solid #e3ece8;
    border-radius: 19px;
    padding: 24px;
    margin-bottom: 18px;
}

.panel-title {
    color: #173e38;
    font-size: 19px;
    font-weight: 800;
    font-family: Manrope;
}

.panel-caption {
    font-size: 13px;
    color: #84928e;
}

.result-box {
    background: white;
    border: 1px solid #e1ebe7;
    border-radius: 19px;
    padding: 26px;
    margin-bottom: 18px;
}

.result-label {
    color: #7c8c87;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
    text-transform: uppercase;
}

.result-name {
    font-family: Manrope;
    font-size: 30px;
    font-weight: 800;
    color: #137467;
    margin-top: 9px;
}

.metric {
    background: #edf6f2;
    padding: 14px;
    border-radius: 12px;
    margin-top: 12px;
}

.metric-label {
    color: #72837e;
    font-size: 11px;
    font-weight: 700;
}

.metric-value {
    color: #126b5e;
    font-size: 24px;
    font-weight: 800;
    font-family: Manrope;
}

.stButton > button {
    background: #13796c;
    color: white;
    border: 0;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #105d53;
    color: white;
    border: 0;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #9abdb2;
    padding: 15px;
    border-radius: 15px;
}

div[data-testid="stProgressBar"] > div > div {
    background: #178477;
}

.footer {
    border-top: 1px solid #e1eae6;
    margin-top: 40px;
    padding: 23px 10px;
    text-align: center;
    color: #84918d;
    font-size: 12px;
}

div[role="radiogroup"] {
    display: flex;
    flex-direction: row;
    gap: 12px;
    background: white;
    border: 1px solid #e4ece9;
    padding: 10px 13px;
    border-radius: 13px;
}

div[role="radiogroup"] label {
    font-weight: 700;
    color: #315b53;
}

@media(max-width: 768px) {
    .hero {
        padding: 30px 23px;
    }
    .hero h1 {
        font-size: 31px;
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

def read_checkpoint(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def get_weights(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def build_model(path, class_count):
    checkpoint = read_checkpoint(path)
    weights = get_weights(checkpoint)

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        class_count
    )

    model.load_state_dict(weights)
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
            except (ValueError, TypeError):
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
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = F.softmax(output, dim=1)[0]

    return probabilities.cpu().tolist()


def show_probabilities(classes, probabilities):
    for name, score in zip(classes, probabilities):
        st.write(
            f"**{name.replace('_', ' ')}**  ·  {score * 100:.2f}%"
        )
        st.progress(float(score))


def uploaded_hash(upload):
    return __import__("hashlib").sha256(upload.getvalue()).hexdigest()


# =====================================================
# BRAND AND HORIZONTAL NAVIGATION
# =====================================================

st.markdown("""
<div class="brand">
    <div class="brand-icon">🦷</div>
    <div>
        <div class="brand-name">OralCare</div>
        <div class="brand-caption">SMART ORAL SCREENING PLATFORM</div>
    </div>
</div>
""", unsafe_allow_html=True)

nav_options = ["Home", "Image Screen", "Intraoral Screening"]

selected_page = st.radio(
    "Navigation",
    nav_options,
    horizontal=True,
    label_visibility="collapsed",
    key="top_navigation",
    index=nav_options.index(st.session_state.page)
)

if selected_page != st.session_state.page:
    if selected_page == "Intraoral Screening":
        if (
            st.session_state.cancer_result
            and st.session_state.cancer_result["class"].lower() == "non-cancer"
        ):
            st.session_state.page = "Intraoral"
        else:
            st.warning("Complete cancer screening with a Non-Cancer result first.")
    else:
        st.session_state.page = (
            "Image Screen" if selected_page == "Image Screen" else "Home"
        )
    st.rerun()

st.divider()

# =====================================================
# HOME PAGE
# =====================================================

def home_page():

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">WELCOME TO ORALCARE</div>
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
            Take a step towards better oral health with
            AI-assisted oral image screening.
        </p>
        <div class="hero-tag">AI-ASSISTED ORAL IMAGE ANALYSIS</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-kicker">YOUR SCREENING JOURNEY</div>',
                unsafe_allow_html=True)

    st.markdown("## Start with Oral Cancer Screening")
    st.markdown(
        '<div class="section-description">'
        'Upload an oral image to begin the screening process.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.15, 1], gap="large")

    with col1:
        if os.path.exists(HERO_PATH):
            st.image(
                HERO_PATH,
                use_container_width=True
            )
        else:
            st.markdown("""
            <div class="panel" style="min-height:245px;display:flex;
            justify-content:center;align-items:center;text-align:center;">
                <div>
                    <div style="font-size:60px;">🦷</div>
                    <h3>Oral Health Screening</h3>
                    <p>Professional oral image analysis platform</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="panel">
            <div class="section-kicker">STEP 01</div>
            <h3>Oral Cancer Screening</h3>
            <p>
                Analyse oral images using the binary
                classification model.
            </p>
            <div class="metric">
                <div class="metric-label">MODEL CATEGORIES</div>
                <div style="font-weight:800;color:#176d60;">
                    Cancer / Non-Cancer
                </div>
            </div>
        </div>
        <div class="panel">
            <div class="section-kicker">STEP 02</div>
            <h3>Intraoral Classification</h3>
            <p>
                Continue to six-class disease classification
                after the Non-Cancer screening result.
            </p>
            <div class="metric">
                <div class="metric-label">DISEASE CATEGORIES</div>
                <div style="font-weight:800;color:#176d60;">
                    6 classifications
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Start Oral Screening →", use_container_width=True):
        st.session_state.page = "Image Screen"
        st.rerun()

    st.markdown("""
    <div class="footer">
        OralCare · AI-assisted oral screening platform
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# CANCER SCREENING PAGE
# =====================================================

def cancer_screening_page():

    st.markdown('<div class="section-kicker">STEP 01 · INITIAL SCREENING</div>',
                unsafe_allow_html=True)
    st.title("Oral Cancer Screening")
    st.markdown(
        '<div class="section-description">'
        'Upload a clear intraoral photograph for image classification.'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        model, classes = load_cancer_model()
    except Exception as error:
        st.error(f"Unable to load cancer model: {error}")
        return

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Upload Oral Image</div>
            <div class="panel-caption">
                JPG, JPEG or PNG · Clear, well-lit images recommended
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Choose oral image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded oral image",
                     use_container_width=True)

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Screening Result</div>
            <div class="panel-caption">
                Run the model to view classification and score analysis.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if uploaded:
            current_hash = uploaded_hash(uploaded)

            if current_hash != st.session_state.cancer_image_hash:
                st.session_state.cancer_result = None
                st.session_state.cancer_image_hash = current_hash

            if st.button("Start Cancer Screening", use_container_width=True):
                with st.spinner("Analysing oral image..."):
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
                <div class="result-box">
                    <div class="result-label">PREDICTED CLASSIFICATION</div>
                    <div class="result-name">{result["class"]}</div>
                    <div class="metric">
                        <div class="metric-label">MODEL SCORE</div>
                        <div class="metric-value">
                            {result["confidence"]:.2f}%
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("### Probability Analysis")
            show_probabilities(result["classes"], result["scores"])

            if result["class"].lower() == "cancer":
                st.error(
                    "The model classified this image as Cancer. "
                    "Prompt evaluation by a qualified dental or medical "
                    "professional is recommended."
                )
                st.markdown("**Referral: Professional evaluation recommended.**")

            elif result["class"].lower() == "non-cancer":
                st.success("Non-Cancer classification completed.")
                st.warning(
                    "This result does not rule out cancer or other oral "
                    "conditions. Seek professional assessment when appropriate."
                )

                if st.button(
                    "Continue to Intraoral Disease Screening →",
                    use_container_width=True
                ):
                    st.session_state.page = "Intraoral"
                    st.rerun()

        else:
            st.info("Upload an image and start cancer screening.")

    st.markdown("""
    <div class="footer">
        OralCare · AI-assisted screening, not a medical diagnosis
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# INTRAORAL SCREENING PAGE
# =====================================================

def intraoral_screening_page():

    if (
        not st.session_state.cancer_result
        or st.session_state.cancer_result["class"].lower() != "non-cancer"
    ):
        st.warning("Complete Oral Cancer Screening first.")
        if st.button("Return to Cancer Screening"):
            st.session_state.page = "Image Screen"
            st.rerun()
        return

    st.markdown('<div class="section-kicker">STEP 02 · DISEASE CLASSIFICATION</div>',
                unsafe_allow_html=True)
    st.title("Intraoral Disease Classification")
    st.markdown(
        '<div class="section-description">'
        'Upload an intraoral image to view the six-class model result.'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        model, classes = load_intraoral_model()
    except Exception as error:
        st.error(f"Unable to load intraoral model: {error}")
        return

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Upload Intraoral Image</div>
            <div class="panel-caption">
                JPG, JPEG or PNG · Use a clear intraoral photograph
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Choose intraoral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded intraoral image",
                     use_container_width=True)

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Classification Result</div>
            <div class="panel-caption">
                Six-class prediction and score distribution.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if uploaded:
            current_hash = uploaded_hash(uploaded)

            if current_hash != st.session_state.intraoral_image_hash:
                st.session_state.intraoral_result = None
                st.session_state.intraoral_image_hash = current_hash

            if st.button("Predict Disease Result", use_container_width=True):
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
                <div class="result-box">
                    <div class="result-label">PREDICTED DISEASE CATEGORY</div>
                    <div class="result-name">
                        {result["class"].replace("_", " ")}
                    </div>
                    <div class="metric">
                        <div class="metric-label">MODEL SCORE</div>
                        <div class="metric-value">
                            {result["confidence"]:.2f}%
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("### Prediction Analysis")
            show_probabilities(result["classes"], result["scores"])

            st.info(
                "AI-assisted classification only. A qualified dental "
                "professional must confirm any diagnosis."
            )

        else:
            st.info("Upload an image and click Predict Disease Result.")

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

elif st.session_state.page == "Image Screen":
    cancer_screening_page()

elif st.session_state.page == "Intraoral":
    intraoral_screening_page()

else:
    st.session_state.page = "Home"
    home_page()
