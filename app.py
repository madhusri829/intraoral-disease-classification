
import os
import hashlib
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
    page_title="OralCare | Oral Screening Platform",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PATHS AND MODEL SETTINGS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CANCER_MODEL_PATH = os.path.join(
    MODEL_DIR, "EfficientNet_B0_Oral_Cancer.pth"
)

INTRAORAL_MODEL_PATH = os.path.join(
    MODEL_DIR, "EfficientNet_B0_Intraoral.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f7f9f8;
    color: #173b38;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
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

[data-testid="stSidebar"] {
    background: #103d38;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 8px 4px;
}

.hero {
    background: linear-gradient(
        110deg,
        #103d38 0%,
        #17675e 100%
    );
    padding: 55px 48px;
    border-radius: 24px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    line-height: 1.2;
    margin-bottom: 12px;
}

.hero p {
    color: #d7e9e5;
    font-size: 17px;
    max-width: 650px;
}

.eyebrow {
    color: #a9d8ce;
    font-weight: 700;
    letter-spacing: 2px;
    font-size: 12px;
    text-transform: uppercase;
}

.section-label {
    color: #218578;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.info-card {
    background: white;
    border: 1px solid #e3ece9;
    border-radius: 18px;
    padding: 25px;
    min-height: 190px;
    margin-bottom: 16px;
}

.info-card h3 {
    margin-top: 8px;
    font-size: 21px;
}

.info-card p {
    font-size: 14px;
    line-height: 1.6;
}

.result-card {
    background: white;
    border: 1px solid #e2ece8;
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 16px;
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

.small-note {
    font-size: 12px;
    color: #84918e;
}

.stButton > button {
    background: #14786c;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 700;
    min-height: 45px;
    width: 100%;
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

@media (max-width: 768px) {
    .hero {
        padding: 30px 22px;
    }

    .hero h1 {
        font-size: 30px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL LOADING
# =========================================================

def load_checkpoint(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        return torch.load(
            path,
            map_location=DEVICE
        )


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]

        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]

    return checkpoint


def load_efficientnet(path, number_of_classes):
    checkpoint = load_checkpoint(path)

    state_dict = extract_state_dict(checkpoint)

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        number_of_classes
    )

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    return model, checkpoint


@st.cache_resource
def load_cancer_model():
    model, checkpoint = load_efficientnet(
        CANCER_MODEL_PATH,
        2
    )

    class_mapping = (
        checkpoint.get("class_mapping")
        or checkpoint.get("class_to_idx")
    ) if isinstance(checkpoint, dict) else None

    return model, class_mapping


@st.cache_resource
def load_intraoral_model():
    model, checkpoint = load_efficientnet(
        INTRAORAL_MODEL_PATH,
        6
    )

    class_names = (
        checkpoint.get("class_names", INTRAORAL_CLASSES)
        if isinstance(checkpoint, dict)
        else INTRAORAL_CLASSES
    )

    if len(class_names) != 6:
        class_names = INTRAORAL_CLASSES

    return model, class_names


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_image(model, image):
    image = image.convert("RGB")

    input_tensor = TRANSFORM(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]

    return probabilities.cpu().tolist()


def get_cancer_classes(class_mapping):
    if isinstance(class_mapping, dict):
        try:
            ordered = sorted(
                class_mapping.items(),
                key=lambda item: int(item[1])
            )
            names = [item[0] for item in ordered]

            if len(names) == 2:
                return names
        except (ValueError, TypeError):
            pass

    return CANCER_CLASSES


def format_class_name(name):
    return name.replace("_", " ")


# =========================================================
# COMMON HEADER
# =========================================================

def page_header(label, heading, description):
    st.markdown(
        f"""
        <div class="section-label">{label}</div>
        <h1>{heading}</h1>
        <p>{description}</p>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# HOME PAGE
# =========================================================

def home_page():

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">WELCOME TO ORALCARE</div>
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
            An AI-assisted oral screening platform that helps
            analyse oral images using separate classification models.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Choose your screening model")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="section-label">MODEL 01</div>
            <h3>🦷 Oral Cancer Screening</h3>
            <p>
                Analyse an oral image using the binary
                cancer classification model.
            </p>
            <p><b>Categories:</b> Cancer and Non-Cancer</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Start Oral Cancer Screening",
            key="home_cancer"
        ):
            st.session_state.page = "Oral Cancer Screening"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="section-label">MODEL 02</div>
            <h3>🔬 Intraoral Disease Classification</h3>
            <p>
                Analyse an intraoral image using the
                six-class disease classification model.
            </p>
            <p>
                <b>Categories:</b> Calculus, Caries, Gingivitis,
                Hypodontia, Mouth Ulcers and Tooth Discoloration
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Start Intraoral Classification",
            key="home_intraoral"
        ):
            st.session_state.page = "Intraoral Disease Classification"
            st.rerun()

    st.markdown("""
    <div class="footer">
        OralCare | AI-assisted oral image screening platform
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# CANCER SCREENING PAGE
# =========================================================

def cancer_screening_page():

    page_header(
        "MODEL 01",
        "Oral Cancer Screening",
        "Upload a clear oral image to view the classification result."
    )

    try:
        model, class_mapping = load_cancer_model()
        class_names = get_cancer_classes(class_mapping)

    except Exception as error:
        st.error(f"Unable to load the cancer model: {error}")
        return

    upload_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )

    with upload_col:
        st.markdown("### Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an oral image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(
                image,
                caption="Uploaded oral image",
                use_container_width=True
            )

    with result_col:
        st.markdown("### Screening Result")

        if uploaded_file:
            if st.button(
                "Predict Cancer Result",
                key="predict_cancer"
            ):
                with st.spinner("Analysing image..."):
                    image = Image.open(uploaded_file).convert("RGB")
                    probabilities = predict_image(model, image)

                predicted_index = max(
                    range(len(probabilities)),
                    key=lambda i: probabilities[i]
                )

                predicted_class = class_names[predicted_index]
                confidence = probabilities[predicted_index] * 100

                st.session_state.cancer_result = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "classes": class_names
                }

        result = st.session_state.get("cancer_result")

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-heading">Predicted Classification</div>
                    <div class="result-value">
                        {format_class_name(result["class"])}
                    </div>
                    <p>Model score: {result["confidence"]:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("#### Prediction Analysis")

            for i, class_name in enumerate(result["classes"]):
                score = result["probabilities"][i] * 100

                st.write(
                    f"**{format_class_name(class_name)}** — {score:.2f}%"
                )

                st.progress(float(score / 100))

            if result["class"].lower() == "cancer":
                st.warning(
                    "The model classified this image as Cancer. "
                    "Please arrange a prompt examination by a qualified "
                    "dental or medical professional."
                )
                st.markdown("**Referral Decision: Professional evaluation recommended**")

            else:
                st.info(
                    "The model classified this image as Non-Cancer. "
                    "This result does not rule out disease. Consult a "
                    "professional if you have symptoms or concerns."
                )
                st.markdown("**Referral Decision: Based on clinical symptoms and professional assessment**")

        else:
            st.info("Upload an image and select Predict Cancer Result.")

    st.markdown("""
    <div class="footer">
        Cancer screening output is an AI-assisted result, not a diagnosis.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# INTRAORAL DISEASE CLASSIFICATION PAGE
# =========================================================

def intraoral_screening_page():

    page_header(
        "MODEL 02",
        "Intraoral Disease Classification",
        "Upload a clear intraoral image to identify the predicted category."
    )

    try:
        model, class_names = load_intraoral_model()

    except Exception as error:
        st.error(f"Unable to load the intraoral model: {error}")
        return

    upload_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )

    with upload_col:
        st.markdown("### Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an intraoral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded intraoral image",
                use_container_width=True
            )

    with result_col:
        st.markdown("### Classification Result")

        if uploaded_file:
            if st.button(
                "Predict Disease Result",
                key="predict_intraoral"
            ):
                with st.spinner("Analysing intraoral image..."):
                    image = Image.open(uploaded_file).convert("RGB")
                    probabilities = predict_image(model, image)

                predicted_index = max(
                    range(len(probabilities)),
                    key=lambda i: probabilities[i]
                )

                predicted_class = class_names[predicted_index]
                confidence = probabilities[predicted_index] * 100

                st.session_state.intraoral_result = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "classes": class_names
                }

        result = st.session_state.get("intraoral_result")

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-heading">Predicted Disease Category</div>
                    <div class="result-value">
                        {format_class_name(result["class"])}
                    </div>
                    <p>Model score: {result["confidence"]:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("#### Prediction Analysis")

            for i, class_name in enumerate(result["classes"]):
                score = result["probabilities"][i] * 100

                st.write(
                    f"**{format_class_name(class_name)}** — {score:.2f}%"
                )

                st.progress(float(score / 100))

            st.info(
                "This is an AI-assisted classification result, not a "
                "confirmed diagnosis. Please consult a qualified dental "
                "professional for examination and treatment advice."
            )

        else:
            st.info(
                "Upload an intraoral image and select Predict Disease Result."
            )

    st.markdown("""
    <div class="footer">
        Intraoral Disease Classification | AI-assisted screening
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:white;">🦷 OralCare</h2>
        <p style="color:#c8dfda;">
            ORAL SCREENING PLATFORM
        </p>
        <hr>
        """,
        unsafe_allow_html=True
    )

    page = st.radio(
        "MENU",
        [
            "Home",
            "Oral Cancer Screening",
            "Intraoral Disease Classification"
        ],
        index=[
            "Home",
            "Oral Cancer Screening",
            "Intraoral Disease Classification"
        ].index(st.session_state.page)
    )

    st.session_state.page = page

    st.markdown(
        """
        <hr>
        <p style="font-size:12px;color:#c8dfda;">
            AI-assisted screening platform
        </p>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# MAIN PAGE ROUTING
# =========================================================

if page == "Home":
    home_page()

elif page == "Oral Cancer Screening":
    cancer_screening_page()

elif page == "Intraoral Disease Classification":
    intraoral_screening_page()

else:
    home_page()
