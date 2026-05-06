import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
from huggingface_hub import hf_hub_download
import google.generativeai as genai

st.set_page_config(page_title="Potato Disease Classifier", page_icon="🥔", layout="wide")

# --------------------------------------------------------------------------- #
#  Config                                                                      #
# --------------------------------------------------------------------------- #
HF_REPO = "Tantade/basiccnn"
HF_FILE = "efficientnet_best.pt"

GEMINI_API_KEY = "AIzaSyDNzgg9jrEANvJp84SuCthkR9mTkZV8338"

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
ICONS = {"Early Blight": "🍂", "Late Blight": "🌧️", "Healthy": "✅"}

DESCRIPTIONS = {
    "Early Blight": "Caused by *Alternaria solani*. Dark spots with concentric rings on older leaves.",
    "Late Blight":  "Caused by *Phytophthora infestans*. Water-soaked lesions that spread rapidly.",
    "Healthy":      "No signs of disease detected. The leaf appears healthy.",
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# --------------------------------------------------------------------------- #
#  Model Architecture — EfficientNet-B0                                       #
# --------------------------------------------------------------------------- #
def build_efficientnet(num_classes=3):
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

# --------------------------------------------------------------------------- #
#  Load EfficientNet model (cached)                                            #
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)

    state = torch.load(path, map_location=device, weights_only=False)

    if isinstance(state, nn.Module):
        return state.to(device).eval(), device

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    net = build_efficientnet(num_classes=3)
    net.load_state_dict(state)

    return net.to(device).eval(), device

# --------------------------------------------------------------------------- #
#  Auto-detect available Gemini model                                          #
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_gemini_model():
    genai.configure(api_key=GEMINI_API_KEY)

    preferred = [
        "gemini-1.5-flash",
        "gemini-1.5-flash-latest",
        "gemini-1.5-pro",
        "gemini-1.5-pro-latest",
        "gemini-pro",
    ]

    available = [
        m.name.replace("models/", "")
        for m in genai.list_models()
        if "generateContent" in m.supported_generation_methods
    ]

    for model_name in preferred:
        if model_name in available:
            return model_name

    if available:
        return available[0]

    raise RuntimeError(f"No generateContent-capable Gemini models found. Available: {available}")

# --------------------------------------------------------------------------- #
#  Validate image is a broad leaf (not grass/objects)                         #
# --------------------------------------------------------------------------- #
def validate_potato_leaf(image: Image.Image, model_name: str) -> tuple[bool, str]:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name=model_name)

    prompt = (
        "Look at this image carefully.\n\n"
        "Your job is to check if this image could be a potato plant leaf.\n\n"
        "Answer YES if the image shows:\n"
        "- A broad, oval or elongated leaf (healthy or diseased)\n"
        "- A leaf with spots, lesions, or discoloration\n"
        "- A single detached or damaged leaf that looks like it came from a potato plant\n\n"
        "Answer NO if the image shows:\n"
        "- Grass, narrow blade-like leaves, or tall grass plants\n"
        "- Trees, bushes, or shrubs\n"
        "- Animals, people, vehicles, objects, food\n"
        "- Flowers, fruits, or vegetables (not leaves)\n"
        "- Any plant that is clearly NOT a potato plant\n\n"
        "When in doubt about a broad leaf — answer YES.\n"
        "For grass, narrow leaves, or non-plant images — always answer NO.\n\n"
        "Reply ONLY in this exact format:\n"
        "VALID: yes or no\n"
        "REASON: one short sentence explaining what you see\n\n"
        "Examples:\n"
        "VALID: yes\nREASON: The image shows a broad green leaf with disease spots.\n\n"
        "VALID: no\nREASON: The image shows tall grass with narrow blade-like leaves.\n\n"
        "VALID: no\nREASON: The image shows a cat, not a leaf."
    )

    response = model.generate_content([prompt, image])
    text = response.text.strip()

    is_valid = False
    reason = "Could not determine image type."

    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("VALID:"):
            answer = line.split(":", 1)[1].strip().lower()
            is_valid = answer == "yes"
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()

    return is_valid, reason

# --------------------------------------------------------------------------- #
#  Predict                                                                     #
# --------------------------------------------------------------------------- #
def predict(net, device, image: Image.Image):
    tensor = TRANSFORM(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(net(tensor), dim=1).squeeze().cpu().numpy()
    return int(np.argmax(probs)), probs

# --------------------------------------------------------------------------- #
#  Gemini Remedy Generator                                                     #
# --------------------------------------------------------------------------- #
def get_remedies_gemini(disease: str, confidence: float, model_name: str):
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name=model_name)

    system_context = (
        "You are an expert agricultural advisor specializing in potato crop diseases. "
        "Give clear, actionable farmer-friendly remedies in markdown.\n\n"
    )

    if disease == "Healthy":
        prompt = system_context + (
            f"A potato leaf was classified as Healthy with {confidence:.1f}% confidence.\n\n"
            "Provide a short preventive care guide with:\n"
            "1. Watering Tips\n"
            "2. Fertilization\n"
            "3. Pest & Disease Prevention\n"
            "4. Best Practices\n"
            "Keep it short."
        )
    else:
        prompt = system_context + (
            f"A potato leaf was diagnosed with {disease} with {confidence:.1f}% confidence.\n\n"
            "Give a remedy guide with:\n"
            "1. Immediate Actions\n"
            "2. Chemical Treatment (common fungicides and dosage guidance)\n"
            "3. Organic Remedies\n"
            "4. Prevention\n"
            "5. When to contact an expert\n"
            "Keep it under 250 words."
        )

    response = model.generate_content(prompt)
    return response.text

# --------------------------------------------------------------------------- #
#  UI                                                                          #
# --------------------------------------------------------------------------- #
st.title("🥔 Potato Disease Classifier")
st.markdown("Upload a potato leaf image — the EfficientNet model classifies the disease and Gemini AI suggests remedies.")
st.divider()

# Load EfficientNet model
model_loaded = False
with st.spinner("Loading EfficientNet model from HuggingFace Hub..."):
    try:
        net, device = load_model()
        model_loaded = True
        st.success(f"Model loaded — running on **{str(device).upper()}**")
    except Exception as exc:
        st.error("Failed to load EfficientNet model.")
        st.exception(exc)

# Load Gemini model name
gemini_model_name = None
with st.spinner("Detecting available Gemini model..."):
    try:
        gemini_model_name = get_gemini_model()
        st.info(f"Gemini model selected: **{gemini_model_name}**")
    except Exception as exc:
        st.warning("Could not auto-detect Gemini model. Remedy generation may fail.")
        st.exception(exc)

st.divider()

uploaded_file = st.file_uploader("Choose a potato leaf image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    # ------------------------------------------------------------------ #
    #  Step 1 — Validate image is a broad leaf                            #
    # ------------------------------------------------------------------ #
    image_valid = False

    if gemini_model_name:
        with st.spinner("🔍 Validating image..."):
            try:
                image_valid, reason = validate_potato_leaf(image, gemini_model_name)
            except Exception as exc:
                st.warning("Image validation failed — skipping check and proceeding.")
                st.exception(exc)
                image_valid = True
                reason = "Validation unavailable."
    else:
        image_valid = True
        reason = "Validation skipped (no Gemini model)."

    if not image_valid:
        st.image(image, width=350)
        st.error("❌ Invalid Image — Please upload a potato leaf photo.")
        st.warning(f"**Detected:** {reason}")
        st.info("💡 This classifier only works with **potato plant leaf images**. "
                "Try uploading a clear, close-up photo of a single potato leaf.")
        st.stop()

    # ------------------------------------------------------------------ #
    #  Step 2 — Valid image: show prediction UI                           #
    # ------------------------------------------------------------------ #
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with right:
        st.subheader("Prediction")
        if not model_loaded:
            st.error("Model is not loaded.")
        else:
            with st.spinner("Running inference..."):
                idx, probs = predict(net, device, image)

            label = CLASS_NAMES[idx]
            confidence = float(probs[idx]) * 100

            if label == "Healthy":
                st.success(f"**{ICONS[label]} {label}** — {confidence:.1f}% confidence")
            else:
                st.error(f"**{ICONS[label]} {label}** — {confidence:.1f}% confidence")

            st.markdown("---")
            st.info(DESCRIPTIONS[label])
            st.markdown("---")

            st.markdown("**Probability Breakdown**")
            for cls, prob in zip(CLASS_NAMES, probs):
                st.markdown(f"{ICONS[cls]} **{cls}**")
                st.progress(float(prob), text=f"{float(prob) * 100:.1f}%")

    st.divider()
    st.subheader(f"💊 AI Remedies — {ICONS[label]} {label}")

    if "remedies" not in st.session_state:
        st.session_state["remedies"] = None

    if st.button("✨ Generate Remedies (Gemini AI)", type="primary"):
        if not gemini_model_name:
            st.error("No Gemini model available. Check your API key and internet connection.")
        else:
            try:
                with st.spinner(f"Generating remedies using **{gemini_model_name}**..."):
                    st.session_state["remedies"] = get_remedies_gemini(label, confidence, gemini_model_name)
            except Exception as exc:
                st.error("Failed to get remedies from Gemini AI.")
                st.exception(exc)

    if st.session_state["remedies"]:
        st.markdown(st.session_state["remedies"])