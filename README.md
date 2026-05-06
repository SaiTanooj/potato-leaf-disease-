Overview
This project combines a fine-tuned EfficientNet-B0 model with Gemini AI to help farmers identify and respond to potato crop diseases. Users upload a leaf photo, the model classifies it, and Gemini generates actionable remedies.
Supported Classes:

 Early Blight (Alternaria solani)
Late Blight (Phytophthora infestans)
Healthy
Seven architectures were trained and benchmarked on the same dataset:
ResNet18 · ResNet50 · ResNet101 · VGG16 · MobileNet · EfficientNet-B0 · DenseNet
Training Configuration:

Epochs: 20 with early stopping (patience = 5)
Optimizer: Adam (lr = 1e-3)
Scheduler: ReduceLROnPlateau
Input size: 224×224, ImageNet normalisation
Augmentation: Random horizontal flip, rotation (±20°), colour jitter

EfficientNet-B0 was selected as the final deployment model based on its test accuracy. All model weights are hosted on HuggingFace at
Application
Built with Streamlit. The app runs two stages on every uploaded image:
1. Image Validation (Gemini)
Before classification, Gemini checks whether the image is a valid potato leaf. If not, the pipeline halts and the user is shown the rejection reason.
2. Disease Classification (EfficientNet-B0)
The validated image is pre-processed and passed through the model. The app displays the predicted class, confidence score, and a probability breakdown across all three classes.
3. Remedy Generation (Gemini)
On demand, Gemini generates a structured, farmer-friendly remedy guide tailored to the predicted disease and confidence score.
The model is downloaded automatically from HuggingFace on first run. A valid Gemini API key is required for image validation and remedy generation.
