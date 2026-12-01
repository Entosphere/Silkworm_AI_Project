
import streamlit as st
import json
import os
from pathlib import Path
from streamlit_elements import elements, dashboard, mui

BASE_DIR = Path(__file__).resolve().parent.parent
DESIGN_FILE = BASE_DIR / "app_design.json"
LOGO_FILE = BASE_DIR / "app" / "silkworm_logo.png"

DEFAULT_DESIGN = {
    "title": "🐛 Silkworm AI",
    "subtitle": "AI-Based Silkworm Health and Disease Screening",
    "background": "#FFFFFF",
    "text_color": "#202124",
    "accent": "#16A36A",
    "font_size": 18,
    "title_size": 38,
    "button_color": "#16A36A",
    "button_text": "#FFFFFF",
    "layout": [
        {"i": "logo", "x": 0, "y": 0, "w": 2, "h": 3},
        {"i": "title", "x": 2, "y": 0, "w": 6, "h": 2},
        {"i": "subtitle", "x": 2, "y": 2, "w": 6, "h": 2},
        {"i": "upload", "x": 0, "y": 4, "w": 4, "h": 3},
        {"i": "analysis", "x": 4, "y": 4, "w": 4, "h": 3}
    ]
}


def load_design():
    if DESIGN_FILE.exists():
        try:
            saved = json.loads(
                DESIGN_FILE.read_text(encoding="utf-8")
            )
            result = {**DEFAULT_DESIGN, **saved}
            return result
        except Exception:
            pass

    return DEFAULT_DESIGN.copy()


def save_design(design):
    DESIGN_FILE.write_text(
        json.dumps(design, indent=4),
        encoding="utf-8"
    )


def save_layout(updated_layout):
    design = load_design()
    design["layout"] = updated_layout
    save_design(design)


def design_mode():

    design = load_design()

    st.sidebar.divider()
    st.sidebar.subheader("🎨 Design Studio")

    password = st.sidebar.text_input(
        "Admin password",
        type="password",
        key="design_password"
    )

    correct_password = os.environ.get(
        "SILKWORM_DESIGN_PASSWORD",
        "CHANGE-ME"
    )

    if password != correct_password:
        st.sidebar.caption("Design Studio locked.")
        return

    st.sidebar.success("Design Studio unlocked")

    st.sidebar.subheader("Content")

    design["title"] = st.sidebar.text_input(
        "App title",
        design["title"]
    )

    design["subtitle"] = st.sidebar.text_input(
        "Subtitle",
        design["subtitle"]
    )

    st.sidebar.subheader("Appearance")

    design["background"] = st.sidebar.color_picker(
        "Background",
        design["background"]
    )

    design["text_color"] = st.sidebar.color_picker(
        "Text colour",
        design["text_color"]
    )

    design["accent"] = st.sidebar.color_picker(
        "Accent colour",
        design["accent"]
    )

    design["button_color"] = st.sidebar.color_picker(
        "Button colour",
        design["button_color"]
    )

    design["button_text"] = st.sidebar.color_picker(
        "Button text",
        design["button_text"]
    )

    design["title_size"] = st.sidebar.slider(
        "Title size",
        20, 64,
        int(design["title_size"])
    )

    design["font_size"] = st.sidebar.slider(
        "Body font size",
        12, 32,
        int(design["font_size"])
    )

    st.sidebar.subheader("Logo")

    logo = st.sidebar.file_uploader(
        "Upload your app logo",
        type=["png", "jpg", "jpeg"]
    )

    if logo is not None:
        LOGO_FILE.write_bytes(logo.getvalue())
        st.sidebar.success("Logo uploaded!")
        st.rerun()

    if LOGO_FILE.exists():
        st.sidebar.image(
            str(LOGO_FILE),
            caption="Current logo",
            width=120
        )

        if st.sidebar.button("Remove logo"):
            LOGO_FILE.unlink(missing_ok=True)
            st.rerun()

    st.sidebar.divider()

    if st.sidebar.button("💾 Save Design", type="primary"):
        save_design(design)
        st.sidebar.success("Design saved!")

    if st.sidebar.button("↩ Reset Design"):
        save_design(DEFAULT_DESIGN.copy())
        st.rerun()

    st.divider()
    st.header("🎨 Visual Design Canvas")
    st.caption(
        "Drag elements to reposition them. "
        "Use their corners to resize them."
    )

    layout = [
        dashboard.Item(
            item["i"],
            item["x"],
            item["y"],
            item["w"],
            item["h"]
        )
        for item in design["layout"]
    ]

    def handle_layout_change(updated):
        converted = []

        for item in updated:
            converted.append({
                "i": item["i"],
                "x": item["x"],
                "y": item["y"],
                "w": item["w"],
                "h": item["h"]
            })

        save_layout(converted)

    with elements("silkworm_design_canvas"):

        with dashboard.Grid(
            layout,
            onLayoutChange=handle_layout_change,
            cols=8,
            rowHeight=65,
            draggableHandle=".drag-handle"
        ):

            with mui.Paper(
                key="logo",
                elevation=4,
                sx={
                    "height": "100%",
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "backgroundColor": design["background"]
                }
            ):
                if LOGO_FILE.exists():
                    mui.Avatar(
                        src="/",
                        sx={"width": 70, "height": 70}
                    )
                else:
                    mui.Typography(
                        "🐛",
                        variant="h2"
                    )

            with mui.Paper(
                key="title",
                elevation=4,
                sx={
                    "height": "100%",
                    "padding": "12px",
                    "backgroundColor": design["background"]
                }
            ):
                mui.Typography(
                    design["title"],
                    className="drag-handle",
                    variant="h4",
                    sx={
                        "color": design["text_color"],
                        "fontWeight": "bold"
                    }
                )

            with mui.Paper(
                key="subtitle",
                elevation=4,
                sx={
                    "height": "100%",
                    "padding": "12px",
                    "backgroundColor": design["background"]
                }
            ):
                mui.Typography(
                    design["subtitle"],
                    className="drag-handle",
                    sx={
                        "color": design["text_color"],
                        "fontSize": design["font_size"]
                    }
                )

            with mui.Paper(
                key="upload",
                elevation=4,
                sx={
                    "height": "100%",
                    "padding": "15px",
                    "backgroundColor": design["accent"],
                    "color": "#FFFFFF"
                }
            ):
                mui.Typography(
                    "📷 Upload Silkworm Image",
                    variant="h6"
                )

            with mui.Paper(
                key="analysis",
                elevation=4,
                sx={
                    "height": "100%",
                    "padding": "15px",
                    "backgroundColor": design["button_color"],
                    "color": design["button_text"]
                }
            ):
                mui.Typography(
                    "🔬 Analyse Image",
                    variant="h6"
                )


def apply_design(design):

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {design["background"]};
            color: {design["text_color"]};
            font-size: {design["font_size"]}px;
        }}

        h1 {{
            color: {design["text_color"]};
            font-size: {design["title_size"]}px !important;
        }}

        h2, h3, p, label {{
            color: {design["text_color"]};
        }}

        div.stButton > button {{
            background-color: {design["button_color"]};
            color: {design["button_text"]};
            border: none;
            border-radius: 10px;
            font-weight: 600;
        }}

        div.stButton > button:hover {{
            border: 1px solid {design["accent"]};
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

    if LOGO_FILE.exists():
        st.image(str(LOGO_FILE), width=110)
