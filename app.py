import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models

# -------------------------
# 1. Configuration & Constants
# -------------------------
# Update this path to where your .pth file is located
MODEL_PATH = "deepfake_weights.pth"
CLASS_NAMES = ["FAKE", "REAL"]  # Ensure this order matches your training data (0=FAKE, 1=REAL usually)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# 2. Model Loading (Cached)
# -------------------------
@st.cache_resource
def load_model():
    """
    Loads the ConvNeXt Base architecture and weights.
    """
    try:
        # 1. Load the base architecture (ConvNeXt Base)
        # We don't need 'pretrained=True' here because we are about to overwrite weights
        model = models.convnext_base(weights=None)
        
        # 2. Replicate the classifier modification from your training script
        # Your training code used:
        # model.classifier[2].in_features
        # model.classifier = nn.Sequential(...)
        
        # Get input features from the original classifier
        # In torchvision ConvNeXt, model.classifier is usually:
        # (0): LayerNorm2d
        # (1): Flatten
        # (2): Linear
        in_features = model.classifier[2].in_features 

        # Rebuild the classifier exactly as you did in training
        model.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
        
        # 3. Load the state dict
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        
        model.to(DEVICE)
        model.eval()
        return model
        
    except Exception as e:
        st.error(f"Error loading model from {MODEL_PATH}.")
        st.error(f"Technical Details: {e}")
        return None

# -------------------------
# 3. Transform Pipeline
# -------------------------
def get_transform():
    # ConvNeXt often uses 224x224 or larger. 
    # Standard ImageNet normalization is safe.
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

# -------------------------
# 4. Prediction Function
# -------------------------
def predict(model, image):
    image = image.convert("RGB")
    transform = get_transform()
    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item() * 100

    return CLASS_NAMES[pred_idx], confidence

# -------------------------
# 5. Streamlit UI Layout
# -------------------------
st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️")

st.title("🕵️ Deepfake Image Detector (ConvNeXt)")
st.write("Upload a face image to predict whether it is **REAL** or **FAKE**.")

model = load_model()

if model is not None:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            st.write("### Analysis Result")
            if st.button("Analyze Image"):
                with st.spinner("Analyzing..."):
                    label, conf = predict(model, image)
                
                if label == "FAKE":
                    st.error(f"**Prediction:** {label}")
                else:
                    st.success(f"**Prediction:** {label}")
                
                st.metric(label="Confidence", value=f"{conf:.2f}%")
                st.progress(int(conf))