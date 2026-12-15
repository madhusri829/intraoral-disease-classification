
import os
import hashlib
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OralCare | Oral Screening Platform",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CANCER_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "EfficientNet_B0_Oral_Cancer.pth"
)

INTRAORAL_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "EfficientNet_B0_Intraoral.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
# LOAD ORAL CANCER MODEL
# =====================================================

@st.cache_resource
def load_cancer_model():

    if not os.path.exists(CANCER_MODEL_PATH):
        raise FileNotFoundError(
            "Cancer model not found: " + CANCER_MODEL_PATH
        )

    checkpoint = torch.load(
        CANCER_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        2
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    # The cancer checkpoint uses this mapping:
    # Cancer = 0, Non-Cancer = 1
    class_mapping = checkpoint.get(
        "class_mapping",
        {"Cancer": 0, "Non-Cancer": 1}
    )

    class_names = sorted(
        class_mapping,
        key=lambda name: class_mapping[name]
    )

    return model, class_names


# =====================================================
# LOAD INTRAORAL DISEASE MODEL
# =====================================================

@st.cache_resource
def load_intraoral_model():

    if not os.path.exists(INTRAORAL_MODEL_PATH):
        raise FileNotFoundError(
            "Intraoral model not found: " + INTRAORAL_MODEL_PATH
        )

    checkpoint = torch.load(
        INTRAORAL_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint.get("class_names")

    if not class_names:
        raise ValueError(
            "Class names are missing from the intraoral checkpoint."
        )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    return model, class_names


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_image(model, image, class_names):

    image = image.convert("RGB")

    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    scores = probabilities.cpu().tolist()

    predicted_index = int(torch.argmax(probabilities).item())

    prediction = class_names[predicted_index]
    confidence = scores[predicted_index] * 100

    results = {
        class_names[i]: scores[i] * 100
        for i in range(len(class_names))
    }

    return prediction, confidence, results


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f7f9f8;
}

header {
    background: transparent;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

.brand {
    color: #087f75;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: #687b78;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero {
    background:
        linear-gradient(
            90deg,
            rgba(4, 48, 48, 0.94),
            rgba(4, 48, 48, 0.60)
        ),
        url("https://images.unsplash.com/photo-1606811971618-4486d14f3f99");
    background-size: cover;
    background-position: center;
    padding: 65px 55px;
    border-radius: 20px;
    color: white;
    margin-top: 25px;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    line-height: 1.15;
    color: white;
}

.hero p {
    font-size: 17px;
    color: #e2eeee;
    max-width: 600px;
}

.section-title {
    color: #173d3a;
    font-size: 25px;
    font-weight: 800;
}

.result-card {
    background: white;
    border: 1px solid #e4ece9;
    padding: 24px;
    border-radius: 15px;
    margin-top: 12px;
}

.result-heading {
    color: #087f75;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    color: #173d3a;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

div.stButton > button {
    background-color: #087f75;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 20px;
    font-weight: 700;
}

div.stButton > button:hover {
    background-color: #06665f;
    color: white;
}

.disclaimer {
    color: #71817e;
    font-size: 12px;
    text-align: center;
    padding: 20px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"

if "cancer_prediction" not in st.session_state:
    st.session_state.cancer_prediction = None

if "intraoral_prediction" not in st.session_state:
    st.session_state.intraoral_prediction = None


# =====================================================
# SIDEBAR MENU
# =====================================================

st.sidebar.markdown(
    '<div class="brand">🦷 OralCare</div>',
    unsafe_allow_html=True
)

st.sidebar.caption("ORAL SCREENING PLATFORM")

st.sidebar.divider()

st.sidebar.markdown("### Menu")

page = st.sidebar.radio(
    "Choose a screening module",
    [
        "Home",
        "Oral Cancer Screening",
        "Intraoral Disease Classification"
    ],
    key="navigation",
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.caption("AI-ASSISTED ORAL IMAGE SCREENING")

st.sidebar.caption(
    "Research prototype. Results should be reviewed "
    "by a qualified dental professional."
)


# =====================================================
# HEADER
# =====================================================

col1, col2 = st.columns([3, 1])

with col1:
    st.markdown(
        '<div class="brand">🦷 OralCare</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="brand-subtitle">ORAL SCREENING PLATFORM</div>',
        unsafe_allow_html=True
    )


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
            An AI-assisted oral image screening platform
            designed to support awareness of oral health conditions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Choose Your Screening</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Select one of the available screening models below."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🩺 Oral Cancer Screening")
        st.write(
            "Screen an oral image using the trained "
            "EfficientNet-B0 binary classification model."
        )

        if st.button(
            "Start Oral Cancer Screening",
            use_container_width=True
        ):
            st.session_state.navigation = "Oral Cancer Screening"
            st.rerun()

    with col2:
        st.markdown("### 🦷 Intraoral Disease Classification")
        st.write(
            "Classify an oral image into six intraoral "
            "disease categories."
        )

        if st.button(
            "Start Intraoral Screening",
            use_container_width=True
        ):
            st.session_state.navigation = "Intraoral Disease Classification"
            st.rerun()

    st.divider()

    st.markdown("### Available Intraoral Categories")

    categories = [
        "Calculus",
        "Caries",
        "Gingivitis",
        "Hypodontia",
        "Mouth Ulcers",
        "Tooth Discoloration"
    ]

    cols = st.columns(3)

    for i, category in enumerate(categories):
        with cols[i % 3]:
            st.info(category)


# =====================================================
# ORAL CANCER SCREENING PAGE
# =====================================================

elif page == "Oral Cancer Screening":

    st.markdown("## Oral Cancer Screening")

    st.write(
        "Upload a clear intraoral image to screen it "
        "using the oral cancer classification model."
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown("### Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an oral image",
            type=["jpg", "jpeg", "png"],
            key="cancer_upload"
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Oral Image",
                use_container_width=True
            )

            image_hash = hashlib.md5(
                uploaded_file.getvalue()
            ).hexdigest()

            if st.session_state.get("cancer_image_hash") != image_hash:
                st.session_state.cancer_prediction = None
                st.session_state.cancer_image_hash = image_hash

            predict_button = st.button(
                "Predict Result",
                key="cancer_predict",
                use_container_width=True
            )

        else:
            predict_button = False

    with col2:

        st.markdown("### Screening Result")

        if uploaded_file is None:
            st.info("Upload an image to view the screening result.")

        elif predict_button:

            try:
                with st.spinner("Analyzing oral image..."):

                    model, class_names = load_cancer_model()

                    prediction, confidence, results = predict_image(
                        model,
                        image,
                        class_names
                    )

                    st.session_state.cancer_prediction = {
                        "prediction": prediction,
                        "confidence": confidence,
                        "results": results
                    }

            except Exception as e:
                st.error(f"Unable to process image: {e}")

        result = st.session_state.cancer_prediction

        if result is not None:

            prediction = result["prediction"]
            confidence = result["confidence"]
            results = result["results"]

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-heading">PREDICTED RESULT</div>
                    <div class="result-value">{prediction}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Model confidence score",
                f"{confidence:.2f}%"
            )

            st.markdown("### Probability Analysis")

            for class_name, score in sorted(
                results.items(),
                key=lambda item: item[1],
                reverse=True
            ):

                st.write(
                    f"**{class_name}: {score:.2f}%**"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            if prediction == "Cancer":
                st.warning(
                    "The model classified this image as Cancer. "
                    "This result requires prompt assessment by a "
                    "qualified dental or medical professional."
                )
            else:
                st.info(
                    "The model classified this image as Non-Cancer. "
                    "A non-cancer prediction does not rule out disease. "
                    "Seek professional assessment if you have concerns."
                )

    st.divider()


# =====================================================
# INTRAORAL DISEASE CLASSIFICATION PAGE
# =====================================================

elif page == "Intraoral Disease Classification":

    st.markdown("## Intraoral Disease Classification")

    st.write(
        "Upload an intraoral image to classify it into "
        "one of the six available categories."
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown("### Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an intraoral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_upload"
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Intraoral Image",
                use_container_width=True
            )

            image_hash = hashlib.md5(
                uploaded_file.getvalue()
            ).hexdigest()

            if st.session_state.get("intraoral_image_hash") != image_hash:
                st.session_state.intraoral_prediction = None
                st.session_state.intraoral_image_hash = image_hash

            predict_button = st.button(
                "Predict Result",
                key="intraoral_predict",
                use_container_width=True
            )

        else:
            predict_button = False

    with col2:

        st.markdown("### Screening Result")

        if uploaded_file is None:
            st.info("Upload an image to view the classification result.")

        elif predict_button:

            try:
                with st.spinner("Analyzing intraoral image..."):

                    model, class_names = load_intraoral_model()

                    prediction, confidence, results = predict_image(
                        model,
                        image,
                        class_names
                    )

                    st.session_state.intraoral_prediction = {
                        "prediction": prediction,
                        "confidence": confidence,
                        "results": results
                    }

            except Exception as e:
                st.error(f"Unable to process image: {e}")

        result = st.session_state.intraoral_prediction

        if result is not None:

            prediction = result["prediction"]
            confidence = result["confidence"]
            results = result["results"]

            display_name = prediction.replace("_", " ")

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-heading">PREDICTED CONDITION</div>
                    <div class="result-value">{display_name}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Model confidence score",
                f"{confidence:.2f}%"
            )

            st.markdown("### Probability Analysis")

            for class_name, score in sorted(
                results.items(),
                key=lambda item: item[1],
                reverse=True
            ):

                display_class = class_name.replace("_", " ")

                st.write(
                    f"**{display_class}: {score:.2f}%**"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            st.info(
                "This is an AI-based classification result. "
                "It is not a medical diagnosis. Please consult "
                "a qualified dental professional for assessment."
            )

    st.divider()


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="disclaimer">
    OralCare Research Prototype |
    AI-assisted oral image screening only.
    Model scores are not clinically validated diagnoses.
    Consult a qualified dental professional for assessment.
</div>
""", unsafe_allow_html=True)
