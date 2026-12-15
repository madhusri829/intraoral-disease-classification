
import os
import hashlib
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="OralCare | Intraoral Screening",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "EfficientNet_B0_Intraoral.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ---------------- DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f7f9f8;
    color: #172b35;
}

header, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1250px;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    font-weight: 800;
    color: #123c45;
}

.brand span {
    color: #269b87;
}

.hero {
    background:
      linear-gradient(90deg,
      rgba(8,40,47,.90),
      rgba(8,40,47,.48)),
      url('https://images.unsplash.com/photo-1606811971618-4486d14f3f99?w=1600');
    background-size: cover;
    background-position: center;
    border-radius: 22px;
    min-height: 390px;
    padding: 65px 55px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    color: white;
    margin-top: 25px;
}

.hero h1 {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(35px, 5vw, 58px);
    line-height: 1.12;
    max-width: 650px;
    color: white;
}

.hero p {
    font-size: 17px;
    max-width: 520px;
    line-height: 1.7;
    color: #e1eeee;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    color: #153b43;
}

.upload-panel {
    background: white;
    border: 1px solid #e2eae7;
    padding: 25px;
    border-radius: 18px;
}

.result-panel {
    background: white;
    border: 1px solid #e2eae7;
    border-radius: 18px;
    padding: 28px;
}

.disease-name {
    font-family: 'Manrope', sans-serif;
    font-size: 32px;
    font-weight: 800;
    color: #167c6b;
    overflow-wrap: anywhere;
}

.small-muted {
    color: #71838a;
    font-size: 14px;
}

div.stButton > button {
    background: #147d70;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 13px 25px;
    font-weight: 700;
    width: 100%;
    min-height: 48px;
}

div.stButton > button:hover {
    background: #105e55;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #f8fbfa;
    border: 1px dashed #9bbdb4;
    border-radius: 12px;
    padding: 15px;
}

hr {
    border-color: #e5ece9;
}

@media(max-width: 700px) {
    .hero {
        padding: 35px 24px;
        min-height: 340px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint.get("class_names")

    if not class_names:
        raise ValueError(
            "Class names are missing from the model checkpoint."
        )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, class_names


# ---------------- IMAGE PROCESSING ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image, model, class_names):

    image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    confidence, predicted_index = torch.max(
        probabilities, dim=0
    )

    return (
        class_names[predicted_index.item()],
        confidence.item() * 100,
        probabilities.cpu().tolist()
    )


# ---------------- HEADER ----------------

header1, header2 = st.columns([3, 1])

with header1:
    st.markdown(
        '<div class="brand">Oral<span>Care.</span></div>',
        unsafe_allow_html=True
    )

with header2:
    st.markdown(
        '<p style="text-align:right;color:#55716e;">'
        'ORAL SCREENING PLATFORM</p>',
        unsafe_allow_html=True
    )


# ---------------- LANDING PAGE ----------------

if "screening_open" not in st.session_state:
    st.session_state.screening_open = False

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if not st.session_state.screening_open:

    st.markdown("""
    <div class="hero">
        <h1>Better awareness.<br>Healthier smiles.</h1>
        <p>
        An image-based intraoral disease screening research platform
        designed to review oral images and display
        model-generated classification results.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1, 3])

    with left:
        if st.button("START ORAL SCREENING →"):
            st.session_state.screening_open = True
            st.session_state.prediction = None
            st.rerun()


# ---------------- SCREENING PAGE ----------------

else:

    if st.button("← Back to Home"):
        st.session_state.screening_open = False
        st.session_state.prediction = None
        st.rerun()

    st.write("")

    st.markdown(
        '<div class="section-title">Oral Image Screening</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="small-muted">Upload a clear intraoral image to view '
        'the classification result.</p>',
        unsafe_allow_html=True
    )

    try:
        model, class_names = load_model()
        model_error = None
    except Exception as e:
        model = None
        class_names = []
        model_error = str(e)

    if model_error:
        st.error("Model could not be loaded: " + model_error)

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.subheader("Upload Image")

        uploaded_file = st.file_uploader(
            "Choose an oral image",
            type=["jpg", "jpeg", "png"],
            key="intraoral_uploader"
        )

        if uploaded_file:

            image_bytes = uploaded_file.getvalue()
            image_id = hashlib.md5(image_bytes).hexdigest()

            if st.session_state.get("image_id") != image_id:
                st.session_state.prediction = None
                st.session_state.image_id = image_id

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded oral image",
                use_container_width=True
            )

        else:
            image = None
            st.session_state.prediction = None
            st.session_state.image_id = None

        predict_button = st.button(
            "PREDICT RESULT",
            disabled=(uploaded_file is None or model is None)
        )

    with right:

        st.subheader("Screening Result")

        if predict_button and image is not None and model is not None:

            try:
                with st.spinner("Analyzing oral image..."):

                    predicted_class, confidence, probabilities = predict_image(
                        image,
                        model,
                        class_names
                    )

                st.session_state.prediction = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "classes": class_names
                }

            except Exception as e:
                st.error("Prediction failed: " + str(e))

        if st.session_state.prediction is not None:

            result = st.session_state.prediction

            st.markdown(
                f'<div class="disease-name">{result["class"]}</div>',
                unsafe_allow_html=True
            )

            st.metric(
                "Model confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.divider()

            st.subheader("Prediction Results")

            for name, probability in zip(
                result["classes"],
                result["probabilities"]
            ):

                st.write(
                    f"**{name.replace('_', ' ')}** — "
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

        else:

            st.markdown(
                '<p class="small-muted">Your prediction will appear '
                'here after uploading an image and selecting Predict.</p>',
                unsafe_allow_html=True
            )

    st.write("")

    st.caption(
        "Research prototype only. Results must not be used to diagnose, "
        "exclude, or treat oral disease. Consult a qualified dental "
        "professional for clinical evaluation."
    )
