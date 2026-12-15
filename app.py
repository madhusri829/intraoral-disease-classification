import os
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="OralCare | Intraoral Screening",
    page_icon="🦷",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "EfficientNet_B0_Intraoral.pth"
)

CLASS_NAMES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Hypodontia",
    "Mouth_Ulcers",
    "Tooth_Discoloration"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@st.cache_resource
def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASS_NAMES)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model

st.title("🦷 OralCare")
st.subheader("INTRAORAL DISEASE SCREENING")

st.write(
    "Upload an intraoral image to view the classification result."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload Oral Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Screening Result")

        try:
            model = load_model()

            tensor = transform(image).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)[0]

            predicted_index = probabilities.argmax().item()
            predicted_class = CLASS_NAMES[predicted_index]

            st.success(f"Predicted Class: {predicted_class}")

            st.subheader("Prediction Results")

            for name, score in zip(CLASS_NAMES, probabilities):
                percentage = score.item() * 100
                st.write(f"**{name}: {percentage:.2f}%**")
                st.progress(int(percentage))

        except Exception as error:
            st.error(f"Prediction error: {error}")

st.divider()

st.caption(
    "For research and educational purposes only. "
    "This AI model does not provide a medical diagnosis. "
    "Consult a qualified dental professional."
)
