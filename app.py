
import os
import hashlib
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="OralCare | Oral Screening",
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
# IMAGE TRANSFORM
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
# CANCER MODEL
# =====================================================

@st.cache_resource
def load_cancer_model():

    if not os.path.exists(CANCER_MODEL_PATH):
        raise FileNotFoundError("Cancer model file not found.")

    checkpoint = torch.load(
        CANCER_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 2
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    mapping = checkpoint.get(
        "class_mapping",
        {"Cancer": 0, "Non-Cancer": 1}
    )

    class_names = sorted(
        mapping,
        key=lambda name: mapping[name]
    )

    return model, class_names


# =====================================================
# INTRAORAL MODEL
# =====================================================

@st.cache_resource
def load_intraoral_model():

    if not os.path.exists(INTRAORAL_MODEL_PATH):
        raise FileNotFoundError("Intraoral model file not found.")

    checkpoint = torch.load(
        INTRAORAL_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint.get("class_names")

    if not class_names:
        raise ValueError("Class names missing from checkpoint.")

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
# PREDICTION
# =====================================================

def predict_image(model, image, class_names):

    image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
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
# CSS - ALIGNMENT AND DESIGN
# =====================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: #f7f9f8;
}

/* Main content width and spacing */

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e6eeeb;
}

[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

/* Brand */

.brand {
    color: #087f75;
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 0;
}

.brand-subtitle {
    color: #71817d;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-top: -5px;
}

/* Page headings */

.page-heading {
    color: #173d3a;
    font-size: 31px;
    font-weight: 800;
    margin-top: 15px;
    margin-bottom: 5px;
}

.page-description {
    color: #71817d;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Hero */

.hero {
    background:
        linear-gradient(
            90deg,
            rgba(3, 47, 46, 0.94),
            rgba(3, 47, 46, 0.58)
        ),
        url("https://images.unsplash.com/photo-1606811971618-4486d14f3f99");
    background-size: cover;
    background-position: center;
    border-radius: 18px;
    padding: 65px 55px;
    min-height: 280px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    margin: 28px 0;
}

.hero h1 {
    color: white;
    font-size: 43px;
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
}

.hero p {
    color: #e1eeee;
    font-size: 16px;
    max-width: 580px;
    margin-top: 15px;
}

/* Section heading */

.section-heading {
    color: #173d3a;
    font-size: 23px;
    font-weight: 800;
    margin: 25px 0 8px 0;
}

/* Cards */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid #e5eeeb;
    border-radius: 15px;
}

/* Upload and result card headings */

.card-heading {
    color: #173d3a;
    font-size: 19px;
    font-weight: 800;
    margin-bottom: 15px;
}

/* Result display */

.result-card {
    background: #f0f8f6;
    border: 1px solid #d9ebe6;
    border-radius: 12px;
    padding: 22px;
    margin: 12px 0 18px 0;
    min-height: 115px;
}

.result-label {
    color: #087f75;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1px;
}

.result-value {
    color: #173d3a;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
    overflow-wrap: anywhere;
}

/* Buttons */

div.stButton > button {
    width: 100%;
    min-height: 45px;
    background: #087f75;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #06665f;
    color: white;
}

/* Metrics */

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e6eeeb;
    border-radius: 12px;
    padding: 15px;
}

/* Footer */

.footer {
    color: #71817d;
    font-size: 12px;
    text-align: center;
    padding: 25px 0 10px 0;
}

/* Mobile alignment */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 35px 25px;
        min-height: 230px;
    }

    .hero h1 {
        font-size: 31px;
    }

    .page-heading {
        font-size: 25px;
    }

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
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    '<div class="brand">🦷 OralCare</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div class="brand-subtitle">ORAL SCREENING PLATFORM</div>',
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.markdown("### Navigation")

page = st.sidebar.radio(
    "Select module",
    [
        "Home",
        "Oral Cancer Screening",
        "Intraoral Disease Classification"
    ],
    key="navigation",
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.caption("AI-ASSISTED ORAL SCREENING")
st.sidebar.caption("Research prototype")


# =====================================================
# TOP BRAND HEADER
# =====================================================

st.markdown("""
<div style="
    display:flex;
    align-items:center;
    justify-content:space-between;
    padding: 5px 0 18px 0;
    border-bottom: 1px solid #e5eeeb;
">
    <div>
        <div class="brand">🦷 OralCare</div>
        <div class="brand-subtitle">ORAL SCREENING PLATFORM</div>
    </div>
    <div style="
        color:#71817d;
        font-size:13px;
        font-weight:600;
    ">
        AI-Assisted Screening
    </div>
</div>
""", unsafe_allow_html=True)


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
        '<div class="section-heading">Choose Your Screening</div>',
        unsafe_allow_html=True
    )

    st.write("Select a screening model to continue.")

    col1, col2 = st.columns(2, gap="large")

    with col1:

        with st.container(border=True):

            st.markdown("### 🩺 Oral Cancer Screening")

            st.write(
                "Binary classification of oral images "
                "using the EfficientNet-B0 cancer model."
            )

            st.write("**Classes:** Cancer and Non-Cancer")

            if st.button(
                "Start Oral Cancer Screening",
                key="home_cancer",
                use_container_width=True
            ):
                st.session_state.navigation = "Oral Cancer Screening"
                st.rerun()

    with col2:

        with st.container(border=True):

            st.markdown("### 🦷 Intraoral Disease Classification")

            st.write(
                "Classification of oral images into six "
                "intraoral disease categories."
            )

            st.write("**Classes:** 6 disease categories")

            if st.button(
                "Start Intraoral Screening",
                key="home_intraoral",
                use_container_width=True
            ):
                st.session_state.navigation = "Intraoral Disease Classification"
                st.rerun()

    st.markdown(
        '<div class="section-heading">Available Disease Categories</div>',
        unsafe_allow_html=True
    )

    categories = [
        "Calculus",
        "Caries",
        "Gingivitis",
        "Hypodontia",
        "Mouth Ulcers",
        "Tooth Discoloration"
    ]

    cols = st.columns(3, gap="medium")

    for i, category in enumerate(categories):

        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{category}**")


# =====================================================
# SHARED SCREENING PAGE
# =====================================================

def screening_page(
    title,
    description,
    model_function,
    state_key,
    hash_key,
    upload_key,
    button_key,
    is_cancer=False
):

    st.markdown(
        f'<div class="page-heading">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="page-description">{description}</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(
        [1, 1],
        gap="large",
        vertical_alignment="top"
    )

    with left:

        with st.container(border=True):

            st.markdown(
                '<div class="card-heading">Upload Image</div>',
                unsafe_allow_html=True
            )

            uploaded_file = st.file_uploader(
                "Choose an oral image",
                type=["jpg", "jpeg", "png"],
                key=upload_key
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

                if st.session_state.get(hash_key) != image_hash:

                    st.session_state[state_key] = None
                    st.session_state[hash_key] = image_hash

                predict_button = st.button(
                    "Predict Result",
                    key=button_key,
                    use_container_width=True
                )

            else:
                predict_button = False

    with right:

        with st.container(border=True):

            st.markdown(
                '<div class="card-heading">Screening Result</div>',
                unsafe_allow_html=True
            )

            if uploaded_file is None:

                st.info("Upload an image to view the screening result.")

            elif predict_button:

                try:

                    with st.spinner("Analyzing image..."):

                        model, class_names = model_function()

                        prediction, confidence, results = predict_image(
                            model,
                            image,
                            class_names
                        )

                        st.session_state[state_key] = {
                            "prediction": prediction,
                            "confidence": confidence,
                            "results": results
                        }

                except Exception as e:

                    st.error(f"Unable to process image: {e}")

            result = st.session_state.get(state_key)

            if result is not None:

                prediction = result["prediction"]
                confidence = result["confidence"]
                results = result["results"]

                display_name = prediction.replace("_", " ")

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">PREDICTED RESULT</div>
                        <div class="result-value">{display_name}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    "Model Confidence Score",
                    f"{confidence:.2f}%"
                )

                st.markdown("#### Probability Analysis")

                for class_name, score in sorted(
                    results.items(),
                    key=lambda item: item[1],
                    reverse=True
                ):

                    display_class = class_name.replace("_", " ")

                    st.write(
                        f"**{display_class}** — {score:.2f}%"
                    )

                    st.progress(
                        min(max(score / 100, 0.0), 1.0)
                    )

                if is_cancer:

                    if prediction == "Cancer":

                        st.warning(
                            "The model classified this image as Cancer. "
                            "Prompt professional assessment is important."
                        )

                    else:

                        st.info(
                            "The model classified this image as Non-Cancer. "
                            "This result does not rule out disease."
                        )

                else:

                    st.info(
                        "AI classification result only. "
                        "Consult a qualified dental professional "
                        "for clinical assessment."
                    )


# =====================================================
# ORAL CANCER PAGE
# =====================================================

elif page == "Oral Cancer Screening":

    screening_page(
        title="Oral Cancer Screening",
        description=(
            "Upload a clear oral image to screen it using "
            "the trained oral cancer classification model."
        ),
        model_function=load_cancer_model,
        state_key="cancer_prediction",
        hash_key="cancer_image_hash",
        upload_key="cancer_upload",
        button_key="cancer_predict",
        is_cancer=True
    )


# =====================================================
# INTRAORAL DISEASE PAGE
# =====================================================

elif page == "Intraoral Disease Classification":

    screening_page(
        title="Intraoral Disease Classification",
        description=(
            "Upload an intraoral image to classify it "
            "into one of six disease categories."
        ),
        model_function=load_intraoral_model,
        state_key="intraoral_prediction",
        hash_key="intraoral_image_hash",
        upload_key="intraoral_upload",
        button_key="intraoral_predict",
        is_cancer=False
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    OralCare Research Prototype |
    AI-assisted oral image screening only.
    Model scores are not clinically validated diagnoses.
    Consult a qualified dental professional.
</div>
""", unsafe_allow_html=True)
