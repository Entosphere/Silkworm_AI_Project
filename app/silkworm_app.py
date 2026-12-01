
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from uuid import uuid4

from design_mode import design_mode, apply_design, load_design

st.set_page_config(
    page_title="Silkworm AI",
    page_icon="🐛",
    layout="centered"
)

# DESIGN MODE
design_mode()
DESIGN = load_design()
apply_design(DESIGN)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data_output"

HEALTH_PATH = MODEL_DIR / "mobilenetv3_silkworm_baseline.pth"
DISEASE_PATH = MODEL_DIR / "mobilenetv3_model3_disease.pth"

CONFIDENCE_THRESHOLD = 70.0
DEVICE = torch.device("cpu")

FOLDERS = {
    "healthy": OUTPUT_DIR / "Healthy",
    "unhealthy_non_fungal": OUTPUT_DIR / "Unhealthy_Non_Fungal",
    "fungal": OUTPUT_DIR / "Fungal",
    "grasserie": OUTPUT_DIR / "Grasserie",
    "pebrine": OUTPUT_DIR / "Pebrine",
    "flacherie": OUTPUT_DIR / "Flacherie",
    "unknown_uncertain": OUTPUT_DIR / "Unknown_Uncertain",
}

for folder in FOLDERS.values():
    folder.mkdir(parents=True, exist_ok=True)


def build_transform(size):
    return transforms.Compose([
        transforms.Resize(180),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def build_model(classes):
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(classes)
    )
    return model


@st.cache_resource
def load_models():

    health_ckpt = torch.load(
        HEALTH_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    disease_ckpt = torch.load(
        DISEASE_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    health_classes = health_ckpt["classes"]
    disease_classes = disease_ckpt["class_names"]

    health = build_model(health_classes)
    health.load_state_dict(health_ckpt["model_state_dict"])
    health.eval()

    disease = build_model(disease_classes)
    disease.load_state_dict(disease_ckpt["model_state_dict"])
    disease.eval()

    return (
        health,
        health_classes,
        health_ckpt["image_size"],
        disease,
        disease_classes,
        disease_ckpt["image_size"]
    )


def predict(image, model, classes, image_size):

    tensor = build_transform(image_size)(
        image.convert("RGB")
    ).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]

    index = int(probabilities.argmax())

    return (
        classes[index],
        float(probabilities[index]) * 100,
        probabilities.tolist()
    )


def save_image(image_bytes, original_name, folder):

    extension = Path(original_name).suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png"]:
        extension = ".jpg"

    path = folder / f"{uuid4().hex}{extension}"
    path.write_bytes(image_bytes)

    return path


def show_probabilities(classes, probabilities):

    for name, probability in zip(classes, probabilities):
        st.write(name.replace("_", " ").title())
        st.progress(float(probability))
        st.caption(f"{probability * 100:.2f}%")


st.title(DESIGN["title"])
st.subheader(DESIGN["subtitle"])

st.info(
    "This application is specifically designed for silkworm images. "
    "Upload only silkworm photographs. Results from other organisms, "
    "objects or unrelated images are invalid and must not be relied upon."
)

st.warning(
    "AI predictions are preliminary. Always verify results with a "
    "qualified sericulture expert before making treatment or "
    "management decisions."
)

uploaded = st.file_uploader(
    "Upload a silkworm image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:

    image_bytes = uploaded.getvalue()
    image = Image.open(uploaded).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    st.divider()
    st.subheader("Manual fungal verification")

    manual_fungal = st.checkbox(
        "I have manually verified this image as fungal"
    )

    if st.button("Save manually verified fungal image"):

        if manual_fungal:
            save_image(
                image_bytes,
                uploaded.name,
                FOLDERS["fungal"]
            )
            st.success("Image saved in Fungal.")

        else:
            st.warning("Confirm manual verification first.")

    st.divider()

    if st.button("Analyse Image", type="primary"):

        try:
            with st.spinner("Loading models and analysing image..."):

                (
                    health,
                    health_classes,
                    health_size,
                    disease,
                    disease_classes,
                    disease_size
                ) = load_models()

                st.header("Analysis Results")

                # MODEL 2: HEALTH SCREENING

                st.write("### Model 2 — Health Screening")

                health_class, health_conf, health_probs = predict(
                    image,
                    health,
                    health_classes,
                    health_size
                )

                st.metric(
                    "Health screening confidence",
                    f"{health_conf:.2f}%"
                )

                show_probabilities(
                    health_classes,
                    health_probs
                )

                if health_conf < CONFIDENCE_THRESHOLD:

                    destination = "unknown_uncertain"

                    st.warning(
                        "Uncertain health result. Expert review required."
                    )

                elif health_class.lower() == "healthy":

                    destination = "healthy"

                    st.success("Prediction: HEALTHY")

                elif health_class.lower() == "unhealthy_non_fungal":

                    st.warning("Unhealthy result detected.")

                    # MODEL 3: DISEASE CLASSIFICATION

                    st.write("### Model 3 — Disease Classification")

                    disease_class, disease_conf, disease_probs = predict(
                        image,
                        disease,
                        disease_classes,
                        disease_size
                    )

                    st.metric(
                        "Disease classification confidence",
                        f"{disease_conf:.2f}%"
                    )

                    show_probabilities(
                        disease_classes,
                        disease_probs
                    )

                    normalized_class = disease_class.lower()

                    if disease_conf < CONFIDENCE_THRESHOLD:

                        destination = "unknown_uncertain"

                        st.warning(
                            "Low-confidence disease result. "
                            "Manual verification required."
                        )

                    elif normalized_class in [
                        "grasserie",
                        "pebrine",
                        "flacherie"
                    ]:

                        destination = normalized_class

                        st.success(
                            f"Predicted disease: {disease_class.title()}"
                        )

                    else:

                        destination = "unknown_uncertain"

                        st.warning(
                            "Unrecognized disease class. "
                            "Manual review required."
                        )

                else:

                    destination = "unknown_uncertain"

                    st.warning(
                        "Unknown health class. Manual review required."
                    )

                # SAVE RESULT

                saved_path = save_image(
                    image_bytes,
                    uploaded.name,
                    FOLDERS[destination]
                )

                st.success(
                    f"Image saved in {FOLDERS[destination].name}."
                )

        except Exception as error:

            st.error(f"An error occurred: {error}")


st.divider()
st.subheader("Output Folder Counts")

for folder in FOLDERS.values():

    count = sum(
        1 for p in folder.iterdir() if p.is_file()
    )

    st.write(f"**{folder.name}:** {count} images")


st.caption(
    "Silkworm AI is an experimental educational prototype, "
    "not a veterinary diagnostic system. It is intended exclusively "
    "for silkworm images. Disease predictions are limited to "
    "Flacherie, Pebrine and Grasserie. Expert verification is required."
)
