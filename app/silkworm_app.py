import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from uuid import uuid4

st.set_page_config(
    page_title="Smart Sericulture | Silkworm AI",
    page_icon="🐛",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------- PATHS AND SETTINGS --------------------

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

# -------------------- EMERALD DESIGN --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');

:root {
    --bg: #050807;
    --surface: #0b1712;
    --surface2: #10221a;
    --green: #3ddc97;
    --amber: #e9b44c;
    --ink: #e8f1ec;
    --muted: #91a69a;
    --border: rgba(130,190,155,.16);
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { display: none; }
.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

h1, h2, h3, h4, p, label { color: var(--ink); }
h1 {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: clamp(2.8rem, 6vw, 5rem) !important;
    line-height: 1.02 !important;
    font-weight: 400 !important;
    letter-spacing: -1px;
}
h1 em { color: var(--green); }
h2 {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 2.5rem !important;
    font-weight: 400 !important;
}
h3 { font-size: 1.1rem !important; }

p, .stCaption { color: var(--muted); }

.brandbar {
    display:flex;
    justify-content:space-between;
    align-items:center;
    padding: 12px 0 28px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 38px;
}
.brandname {
    color: var(--green);
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}
.brandname small {
    display:block;
    color:var(--muted);
    font-size:11px;
    font-weight:400;
    letter-spacing:.3px;
    margin-top:4px;
}
.status {
    color:var(--green);
    border:1px solid rgba(61,220,151,.25);
    background:rgba(61,220,151,.07);
    border-radius:30px;
    padding:7px 13px;
    font-size:11px;
}

.eyebrow {
    color:var(--green);
    text-transform:uppercase;
    font-size:11px;
    letter-spacing:2px;
    font-weight:700;
}
.hero-copy {
    color:var(--muted);
    font-size:16px;
    line-height:1.8;
    max-width:650px;
}
.hero-panel, .glass {
    background:linear-gradient(145deg, #10221a, #09130e);
    border:1px solid var(--border);
    border-radius:18px;
    padding:22px;
}
.hero-panel img {
    width:100%;
    border-radius:12px;
}
.chip {
    display:inline-block;
    border:1px solid var(--border);
    border-radius:30px;
    padding:7px 12px;
    margin:5px 5px 5px 0;
    color:var(--muted);
    font-size:11px;
}
.section-label {
    color:var(--green);
    font-size:11px;
    letter-spacing:2px;
    text-transform:uppercase;
    font-weight:700;
    margin-top:48px;
}
.section-intro {
    color:var(--muted);
    max-width:650px;
    line-height:1.7;
}
div[data-testid="stFileUploader"] {
    background:var(--surface);
    border:1px dashed rgba(61,220,151,.35);
    border-radius:14px;
    padding:14px;
}
div[data-testid="stFileUploader"] section {
    background:transparent;
}
div[data-testid="stFileUploader"] small { color:var(--muted); }

.stButton > button {
    background:var(--green);
    color:#06120b;
    border:0;
    border-radius:9px;
    padding: .65rem 1.4rem;
    font-weight:700;
    min-height:44px;
}
.stButton > button:hover {
    background:#72edb5;
    color:#06120b;
    border:0;
}
.stButton > button:focus { color:#06120b; }

div[data-testid="stMetric"] {
    background:var(--surface);
    border:1px solid var(--border);
    border-radius:13px;
    padding:16px;
}
div[data-testid="stMetricLabel"] { color:var(--muted); }
div[data-testid="stMetricValue"] { color:var(--green); }

div[data-testid="stProgress"] > div > div {
    background:var(--green);
}
div[data-testid="stProgress"] {
    background:#1a2a21;
}

div[data-baseweb="tab-list"] {
    gap:8px;
    border-bottom:1px solid var(--border);
}
button[data-baseweb="tab"] {
    color:var(--muted);
}
button[data-baseweb="tab"][aria-selected="true"] {
    color:var(--green);
}
div[data-baseweb="tab-highlight"] { background:var(--green); }

.advisory {
    background:var(--surface);
    border:1px solid var(--border);
    border-left:3px solid var(--green);
    padding:17px 20px;
    border-radius:10px;
    margin:10px 0;
}
.advisory h4 { color:var(--green); margin:0 0 8px; }
.advisory p { margin:0; line-height:1.65; }

.warning-note {
    background:rgba(233,180,76,.08);
    border:1px solid rgba(233,180,76,.25);
    border-radius:12px;
    padding:15px 18px;
    color:#e9d3a5;
    line-height:1.6;
    margin:18px 0;
}
.footer {
    border-top:1px solid var(--border);
    margin-top:55px;
    padding-top:20px;
    color:var(--muted);
    font-size:11px;
}
[data-testid="stImage"] img { border-radius:12px; }
.stButton > button[kind="primary"] {
    background: #3ddc97 !important;
    color: #04130b !important;
    border: 1px solid #3ddc97 !important;
    font-weight: 800 !important;
}
.stButton > button[kind="primary"]:hover {
    background: #8af0bd !important;
    color: #04130b !important;
}
.stButton > button[kind="primary"] p {
    color: #04130b !important;
}
.stButton > button[kind="primary"] {
    background: #3ddc97 !important;
    color: #04130b !important;
    border: 1px solid #3ddc97 !important;
    font-weight: 800 !important;
}
.stButton > button[kind="primary"]:hover {
    background: #8af0bd !important;
    color: #04130b !important;
}
.stButton > button[kind="primary"] p {
    color: #04130b !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL FUNCTIONS --------------------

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
        HEALTH_PATH, map_location=DEVICE, weights_only=True
    )
    disease_ckpt = torch.load(
        DISEASE_PATH, map_location=DEVICE, weights_only=True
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
        health, health_classes, health_ckpt["image_size"],
        disease, disease_classes, disease_ckpt["image_size"]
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
        st.write(f"**{name.replace('_', ' ').title()}**")
        st.progress(float(probability))
        st.caption(f"{probability * 100:.2f}%")

# -------------------- DISEASE ADVISORIES --------------------

ADVISORIES = {
    "grasserie": {
        "name": "Grasserie",
        "summary": "A suspected viral disease. Take hygiene precautions and seek expert confirmation.",
        "focus": ["Hygiene", "Climate control", "Leaf quality"],
        "sections": [
            ("Immediate Action", [
                ("Promptly remove", "suspected diseased larvae from the rearing bed.")
            ]),
            ("Affected Larvae Management", [
                ("Arrange safe disposal", "according to local sericulture guidance.")
            ]),
            ("Rearing Environment", [
                ("Disinfect", "trays and equipment using approved procedures."),
                ("Maintain suitable", "temperature and humidity.")
            ]),
            ("Prevention for the Next Batch", [
                ("Provide good-quality", "mulberry leaves."),
                ("Avoid overcrowding", "in rearing beds.")
            ])
        ]
    },
    "flacherie": {
        "name": "Flacherie",
        "summary": "A disease complex associated with gut infection and rearing stress. Leaf quality and bed hygiene are important.",
        "focus": ["Leaf quality", "Bed hygiene", "Gentle handling"],
        "sections": [
            ("Immediate Action", [
                ("Remove", "suspected infected larvae.")
            ]),
            ("Affected Larvae Management", [
                ("Arrange appropriate disposal", "of removed larvae."),
                ("Avoid injuries", "while handling larvae.")
            ]),
            ("Rearing Environment", [
                ("Maintain stable", "temperature and humidity."),
                ("Prevent overcrowding", "and accumulation of faecal matter.")
            ]),
            ("Prevention for the Next Batch", [
                ("Avoid dirty, over-stored", "and poor-quality mulberry leaves.")
            ])
        ]
    },
    "pebrine": {
        "name": "Pebrine",
        "summary": "A microsporidian disease that can pass from infected mother moths to eggs. Testing and disease-free seed are essential preventive measures.",
        "focus": ["Certified layings", "Microscopy", "Expert oversight"],
        "sections": [
            ("Immediate Action", [
                ("Seek microscopic examination", "when infection is suspected.")
            ]),
            ("Affected Larvae Management", [
                ("Manage confirmed infected crops", "under qualified sericulture expert guidance.")
            ]),
            ("Rearing Environment", [
                ("Disinfect", "rearing and grainage equipment using approved protocols."),
                ("Maintain strict hygiene.", "")
            ]),
            ("Prevention for the Next Batch", [
                ("Use certified disease-free layings", "that have undergone microscopic testing."),
                ("Ensure mother-moth examination", "during egg production.")
            ])
        ]
    }
}

def show_advisory(disease):
    info = ADVISORIES[disease]

    st.markdown(f"### {info['name']} — Precautions")
    st.write(info["summary"])

    st.caption("KEY FOCUS: " + "  ·  ".join(info["focus"]))

    for heading, actions in info["sections"]:
        items = "".join(
            f"<li><b>{bold}</b> {detail}</li>"
            for bold, detail in actions
        )
        st.markdown(
            f'<div class="advisory"><h4>{heading}</h4><ul>{items}</ul></div>',
            unsafe_allow_html=True
        )

    st.caption(
        "Follow local sericulture extension guidance for approved "
        "disinfectants and procedures."
    )

# -------------------- HEADER --------------------

st.markdown("""
<div class="brandbar">
  <div class="brandname">
    SMART SERICULTURE
    <small>Silkworm Health Intelligence</small>
  </div>
  <div class="status">● AI Analysis Platform</div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.35, 0.85], gap="large")

with left:
    st.markdown('<div class="eyebrow">AI-POWERED SILKWORM HEALTH ANALYSIS</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<h1>See disease <em>before</em> it spreads through the rearing bed.</h1>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="hero-copy">Upload a photograph of a silkworm larva. '
        'Smart Sericulture screens its health, classifies recognised diseases '
        'and provides practical precautionary guidance.</div>',
        unsafe_allow_html=True
    )
    st.markdown("""
    <span class="chip">Bombyx mori larvae</span>
    <span class="chip">3 disease classes</span>
    <span class="chip">AI-assisted analysis</span>
    """, unsafe_allow_html=True)

with right:
    sample_path = BASE_DIR / "emerald-ui" / "img" / "sample.png"
    if sample_path.exists():
        st.image(str(sample_path), use_container_width=True)
    st.markdown(
        '<div class="hero-panel"><span class="eyebrow">SMART SERICULTURE</span>'
        '<p>Computer vision supporting healthier silkworm rearing.</p></div>',
        unsafe_allow_html=True
    )

st.markdown('<div class="section-label">STEP 01 · UPLOAD</div>',
            unsafe_allow_html=True)
st.header("Analyze a silkworm")
st.markdown(
    '<div class="section-intro">Use a clear, well-lit photograph of a '
    'single silkworm larva. Images of other organisms or objects are '
    'unsupported and may produce unreliable results.</div>',
    unsafe_allow_html=True
)

upload_col, preview_col = st.columns([1, 1], gap="large")

with upload_col:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Choose a silkworm image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG and PNG."
    )
    st.markdown("""
    <p>For better image quality:</p>
    <ul>
      <li>Photograph one larva clearly.</li>
      <li>Use daylight or soft lighting.</li>
      <li>Keep the body in focus.</li>
    </ul>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with preview_col:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("**IMAGE PREVIEW**")
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption=uploaded.name, use_container_width=True)
    else:
        st.info("Your uploaded image will appear here.")
    st.markdown('</div>', unsafe_allow_html=True)

if uploaded is not None:
    image_bytes = uploaded.getvalue()

    st.markdown('<div class="section-label">MANUAL VERIFICATION</div>',
                unsafe_allow_html=True)
    manual_fungal = st.checkbox(
        "I have manually verified this image as fungal"
    )

    if st.button("Save manually verified fungal image"):
        if manual_fungal:
            save_image(image_bytes, uploaded.name, FOLDERS["fungal"])
            st.success("Image saved in Fungal.")
        else:
            st.warning("Confirm manual verification first.")

    st.markdown("---")

    if st.button("Analyse Image", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading models and analysing image..."):
                (
                    health, health_classes, health_size,
                    disease, disease_classes, disease_size
                ) = load_models()

                st.markdown(
                    '<div class="section-label">STEP 02 · REPORT</div>',
                    unsafe_allow_html=True
                )
                st.header("Analysis Results")

                st.info(
                    "This application currently runs health screening "
                    "followed by disease classification when an unhealthy "
                    "result is predicted. It does not currently run a "
                    "separate silkworm-detection model."
                )

                st.subheader("Health Screening")
                health_class, health_conf, health_probs = predict(
                    image, health, health_classes, health_size
                )

                st.metric("Health screening confidence", f"{health_conf:.2f}%")
                show_probabilities(health_classes, health_probs)

                destination = "unknown_uncertain"
                detected_disease = None

                if health_conf < CONFIDENCE_THRESHOLD:
                    st.warning(
                        "Uncertain health result. Expert review required."
                    )

                elif health_class.lower() == "healthy":
                    destination = "healthy"
                    st.success("Prediction: HEALTHY")

                elif health_class.lower() == "unhealthy_non_fungal":
                    st.warning("An unhealthy result was predicted.")

                    st.subheader("Disease Classification")
                    disease_class, disease_conf, disease_probs = predict(
                        image, disease, disease_classes, disease_size
                    )

                    st.metric(
                        "Disease classification confidence",
                        f"{disease_conf:.2f}%"
                    )
                    show_probabilities(disease_classes, disease_probs)

                    normalized_class = disease_class.lower()

                    if disease_conf < CONFIDENCE_THRESHOLD:
                        st.warning(
                            "Low-confidence disease result. "
                            "Manual verification required."
                        )

                    elif normalized_class in [
                        "grasserie", "pebrine", "flacherie"
                    ]:
                        destination = normalized_class
                        detected_disease = normalized_class
                        st.success(
                            f"Predicted disease: {disease_class.title()}"
                        )

                    else:
                        st.warning(
                            "Unrecognised disease class. Manual review required."
                        )

                else:
                    st.warning(
                        "Unknown health class. Manual review required."
                    )

                saved_path = save_image(
                    image_bytes, uploaded.name, FOLDERS[destination]
                )
                st.success(
                    f"Image saved in {FOLDERS[destination].name}."
                )

                st.markdown(
                    '<div class="section-label">STEP 03 · ACTION</div>',
                    unsafe_allow_html=True
                )
                st.header("Precautions & Recommendations")

                st.markdown("""
                <div class="warning-note">
                <b>Important:</b> AI predictions are preliminary and should
                be confirmed by a qualified sericulture expert. These
                recommendations are preventive guidance, not a guaranteed cure.
                </div>
                """, unsafe_allow_html=True)

                if detected_disease:
                    show_advisory(detected_disease)

                elif destination == "healthy":
                    st.success("Healthy result predicted.")
                    st.markdown("### Healthy Rearing — Maintenance")
                    st.markdown("""
                    - Maintain clean rearing trays and equipment.
                    - Provide fresh, good-quality mulberry leaves.
                    - Maintain suitable temperature and humidity.
                    - Avoid overcrowding and unnecessary handling.
                    - Continue routine observation for changes in larvae.
                    """)

                else:
                    st.warning(
                        "No disease-specific advisory is being selected "
                        "because the result is uncertain. Seek expert review."
                    )

        except Exception as error:
            st.error(f"An error occurred: {error}")

# -------------------- OUTPUT COUNTS --------------------

st.markdown('<div class="section-label">SAVED DATA</div>',
            unsafe_allow_html=True)
st.header("Output Folder Counts")

count_cols = st.columns(4)
for index, (name, folder) in enumerate(FOLDERS.items()):
    count = sum(1 for p in folder.iterdir() if p.is_file())
    with count_cols[index % 4]:
        st.metric(folder.name, count)

st.markdown("""
<div class="footer">
  SMART SERICULTURE · SILKWORM HEALTH INTELLIGENCE
  <br><br>
  Experimental educational prototype. Intended exclusively for silkworm
  images. Disease predictions are limited to Flacherie, Pebrine and
  Grasserie. Expert verification is required.
</div>
""", unsafe_allow_html=True)


