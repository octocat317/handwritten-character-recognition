import streamlit as st
import torch
import numpy as np
import cv2

from streamlit_drawable_canvas import st_canvas
from src.model import CharacterCNN
from src.dataset import train_dataset
from torchvision import transforms


# Load model
@st.cache_resource
def load_model():
    model = CharacterCNN()
    model.load_state_dict(torch.load("models/character_cnn.pth", map_location="cpu"))
    model.eval()
    return model


model = load_model()

st.title("Handwritten Character Recognition")
st.write("Draw a character below and let the CNN recognize it!")

# Drawing canvas
canvas = st_canvas(
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
    return_image_data=True,
)

if st.button("Recognize Character"):
    if canvas.image_data is not None:
        # Extract image
        img = canvas.image_data[:, :, :3].astype(np.uint8)

        # Convert to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Resize to 28x28
        img = cv2.resize(img, (28, 28))

        # Normalize and convert to tensor
        img = img.astype(np.float32) / 255.0

        tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0)

        # Predict
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)

            top_probs, top_indices = torch.topk(probabilities, 3, dim=1)

        st.subheader("Prediction")

        for prob, idx in zip(top_probs[0], top_indices[0]):
            character = train_dataset.classes[idx.item()]
            confidence = prob.item() * 100

            st.write(f"**{character}** — {confidence:.2f}%")
