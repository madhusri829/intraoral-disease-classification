
import os
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="OralCare | Oral Screening",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CANCER_MODEL_PATH = os.path.join(
    MODEL_DIR, "EfficientNet_B0_Oral_Cancer.pth"
)

INTRAORAL_MODEL_PATH = os.path.join(
    MODEL_DIR, "EfficientNet_B0_Intraoral.pth"
)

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

# =========================================================
# IMAGE TRANSFORMATION
# =========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "cancer_result" not in st.session_state:
    st.session_state.cancer_result = None

if "intraoral_result" not in st.session_state:
    st.session_state.intraoral_result = None

# =========================================================
# CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #f7f9f8;
    color: #173b38;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    color: #153d39;
    font-weight: 800;
}

p {
    color: #60716e;
}

.hero {
    background: linear-gradient(110deg, #103d38, #17675e);
    padding: 55px 48px;
    border-radius: 22px;
    color: white;
    margin: 25px 0;
}

.hero h1 {
    color: white;
    font-size: 43px;
    line-height: 1.2;
}

.hero p {
    color: #d7e9e5;
    font-size: 17px;
}

.eyebrow {
    color: #a9d8ce;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.section-label {
    color: #218578;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.info-card {
    background: white;
    border: 1px solid #e3ece9;
    border-radius: 18px;
    padding: 25px;
    min-height: 185px;
    margin-bottom: 15px;
}

.result-card {
    background: white;
    border: 1px solid #e2ece8;
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 18px;
}

.result-heading {
    font-size: 13px;
    color: #758581;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-value {
    color: #126b5f;
    font-family: 'Manrope', sans-serif;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.stButton > button {
    background: #14786c;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #105c53;
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #9ebdb5;
    border-radius: 14px;
    padding: 15px;
}

.footer {
    text-align: center;
    padding: 25px 10px;
    color: #81908c;
    font-size: 12px;
    border-top: 1px solid #e5ece9;
    margin-top: 35px;
}

@media(max-width: 768px) {
    .hero {
        padding: 30px 22px;
    }

    .hero h1 {
        font-size: 30px;
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL LOADING
# =========================================================

def load_checkpoint(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def get_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def build_model(path, number_of_classes):
    checkpoint = load_checkpoint(path)
    state_dict = get_state_dict(checkpoint)

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        number_of_classes
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, checkpoint


@st.cache_resource
def load_cancer_model():
    model, checkpoint = build_model(CANCER_MODEL_PATH, 2)

    mapping = None
    if isinstance(checkpoint, dict):
        mapping = (
            checkpoint.get("class_mapping")
            or checkpoint.get("class_to_idx")
        )

    classes = CANCER_CLASSES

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
    model, checkpoint = build_model(INTRAORAL_MODEL_PATH, 6)

    classes = INTRAORAL_CLASSES

    if isinstance(checkpoint, dict):
        saved_classes = checkpoint.get("class_names")
        if isinstance(saved_classes, list) and len(saved_classes) == 6:
            classes = saved_classes

    return model, classes


# =========================================================
# PREDICTION
# =========================================================

def predict_image(model, image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = F.softmax(output, dim=1)[0]

    return probabilities.cpu().tolist()


def display_probabilities(classes, probabilities):
    for class_name, score in zip(classes, probabilities):
        percentage = score * 100
        st.write(f"**{class_name.replace('_', ' ')}** — {percentage:.2f}%")
        st.progress(float(score))


# =========================================================
# HORIZONTAL NAVIGATION
# =========================================================

st.markdown("""
<div style="display:flex;align-items:center;gap:10px;margin-bottom:15px;">
    <span style="font-size:28px;">🦷</span>
    <span style="font-family:Manrope;font-size:25px;font-weight:800;color:#153d39;">
        OralCare
    </span>
    <span style="color:#71837f;font-size:12px;margin-left:8px;">
        ORAL SCREENING PLATFORM
    </span>
</div>
""", unsafe_allow_html=True)

nav1, nav2, nav3 = st.columns(3)

with nav1:
    if st.button("Home", key="nav_home", use_container_width=True):
        st.session_state.page = "Home"
        st.rerun()

with nav2:
    if st.button("Image Screen", key="nav_screen", use_container_width=True):
        st.session_state.page = "Image Screen"
        st.rerun()

with nav3:
    if st.button(
        "Intraoral Screening",
        key="nav_intraoral",
        use_container_width=True
    ):
        if (
            st.session_state.cancer_result
            and st.session_state.cancer_result["class"].lower() == "non-cancer"
        ):
            st.session_state.page = "Intraoral"
            st.rerun()
        else:
            st.warning(
                "Complete Oral Cancer Screening with a Non-Cancer result first."
            )

st.divider()

# =========================================================
# HOME PAGE
# =========================================================

def home_page():

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">WELCOME TO ORALCARE</div>
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
            An AI-assisted oral screening platform designed to
            analyse oral images using classification models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="section-label">STEP 01</div>
            <h3>🦷 Oral Cancer Screening</h3>
            <p>
                Analyse an oral image using the cancer
                classification model.
            </p>
            <b>Cancer / Non-Cancer</b>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Start Screening", key="home_start", use_container_width=True):
            st.session_state.page = "Image Screen"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="section-label">STEP 02</div>
            <h3>🔬 Intraoral Disease Classification</h3>
            <p>
                Continue to the six-class intraoral model
                after the Non-Cancer screening result.
            </p>
            <b>Six disease categories</b>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Open Intraoral Screening",
            key="home_intraoral",
            use_container_width=True
        ):
            if (
                st.session_state.cancer_result
                and st.session_state.cancer_result["class"].lower() == "non-cancer"
            ):
                st.session_state.page = "Intraoral"
                st.rerun()
            else:
                st.warning("Complete cancer screening first.")

    st.markdown("""
    <div class="footer">
        OralCare | AI-assisted oral screening platform
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# CANCER SCREENING
# =========================================================

def cancer_screening_page():

    st.markdown('<div class="section-label">STEP 01</div>', unsafe_allow_html=True)
    st.title("Oral Cancer Screening")
    st.write("Upload a clear oral image to view the classification result.")

    try:
        model, classes = load_cancer_model()
    except Exception as error:
        st.error(f"Unable to load cancer model: {error}")
        return

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an oral image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, use_container_width=True)

    with right:
        st.subheader("Screening Result")

        if uploaded_file:
            if st.button("Start Cancer Screening", key="cancer_predict",
                         use_container_width=True):

                with st.spinner("Analysing oral image..."):
                    image = Image.open(uploaded_file).convert("RGB")
                    probabilities = predict_image(model, image)

                index = max(
                    range(len(probabilities)),
                    key=lambda i: probabilities[i]
                )

                predicted_class = classes[index]

                st.session_state.cancer_result = {
                    "class": predicted_class,
                    "probabilities": probabilities,
                    "classes": classes,
                    "confidence": probabilities[index] * 100
                }

                st.rerun()

        result = st.session_state.cancer_result

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-heading">Predicted Classification</div>
                    <div class="result-value">{result["class"]}</div>
                    <p>Model score: {result["confidence"]:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.subheader("Probability Analysis")
            display_probabilities(
                result["classes"],
                result["probabilities"]
            )

            if result["class"].lower() == "cancer":
                st.error(
                    "Cancer classification detected by the model. "
                    "Please seek prompt evaluation by a qualified professional."
                )
                st.markdown("**Referral: Professional evaluation recommended.**")

            elif result["class"].lower() == "non-cancer":
                st.success("Non-Cancer classification completed.")

                st.warning(
                    "A Non-Cancer result does not rule out disease. "
                    "Seek professional evaluation if you have symptoms or concerns."
                )

                if st.button(
                    "Continue to Intraoral Screening →",
                    key="continue_intraoral",
                    use_container_width=True
                ):
                    st.session_state.page = "Intraoral"
                    st.rerun()

        else:
            st.info("Upload an image and click Start Cancer Screening.")

    st.markdown("""
    <div class="footer">
        OralCare | Cancer screening is an AI-assisted result, not a diagnosis.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# INTRAORAL DISEASE SCREENING
# =========================================================

def intraoral_screening_page():

    st.markdown('<div class="section-label">STEP 02</div>', unsafe_allow_html=True)
    st.title("Intraoral Disease Classification")
    st.write("Upload an intraoral image to view the predicted category.")

    if (
        not st.session_state.cancer_result
        or st.session_state.cancer_result["class"].lower() != "non-cancer"
    ):
        st.warning("Complete cancer screening with a Non-Cancer result first.")

        if st.button("Go to Cancer Screening"):
            st.session_state.page = "Image Screen"
            st.rerun()
        return

    try:
        model, classes = load_intraoral_model()
    except Exception as error:
        st.error(f"Unable to load intraoral model: {error}")
        return

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an intraoral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, use_container_width=True)

    with right:
        st.subheader("Classification Result")

        if uploaded_file:
            if st.button(
                "Predict Disease Result",
                key="intraoral_predict",
                use_container_width=True
            ):

                with st.spinner("Analysing intraoral image..."):
                    image = Image.open(uploaded_file).convert("RGB")
                    probabilities = predict_image(model, image)

                index = max(
                    range(len(probabilities)),
                    key=lambda i: probabilities[i]
                )

                st.session_state.intraoral_result = {
                    "class": classes[index],
                    "probabilities": probabilities,
                    "classes": classes,
                    "confidence": probabilities[index] * 100
                }

                st.rerun()

        result = st.session_state.intraoral_result

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-heading">Predicted Disease Category</div>
                    <div class="result-value">
                        {result["class"].replace("_", " ")}
                    </div>
                    <p>Model score: {result["confidence"]:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.subheader("Prediction Analysis")
            display_probabilities(
                result["classes"],
                result["probabilities"]
            )

            st.info(
                "This is an AI-assisted classification result, not a "
                "confirmed diagnosis. Consult a qualified dental professional."
            )

        else:
            st.info("Upload an image and click Predict Disease Result.")

    st.markdown("""
    <div class="footer">
        OralCare | Intraoral disease classification
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MAIN PAGE ROUTING
# =========================================================

if st.session_state.page == "Home":

    home_page()

elif st.session_state.page == "Image Screen":

    cancer_screening_page()

elif st.session_state.page == "Intraoral":

    intraoral_screening_page()

else:

    st.session_state.page = "Home"
    home_page()
