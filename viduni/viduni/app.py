import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import tempfile
import os
import time
import plotly.graph_objects as go
from collections import defaultdict
from cognicheck_ui import render_cognicheck_tab
import pickle

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Confusion Level Detection",
    page_icon="🧠",
    layout="wide",
)

# ─────────────────────────────────────────────
# Custom CSS — premium dark look
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0d1117; }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #8b949e;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.2rem 1.6rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #a78bfa;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #8b949e;
        margin-top: 0.2rem;
    }

    /* tab strip */
    div[data-baseweb="tab-list"] {
        gap: 6px;
        background: #161b22;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #30363d;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1.4rem;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    .info-box {
        background: #161b22;
        border-left: 4px solid #a78bfa;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        color: #c9d1d9;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Hero header
# ─────────────────────────────────────────────
st.markdown('<div class="hero-title">🧠 Confusion Level Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Real-time student confusion analysis powered by YOLOv8 — '
    'upload an image, a video clip, or start your webcam.</div>',
    unsafe_allow_html=True,
)

@st.dialog("🧠 Check Dementia Prediction")
def dementia_prediction_modal():
    st.markdown("Enter patient details to predict dementia status.")
    
    col1, col2 = st.columns(2)
    with col1:
        visit = st.number_input("Visit Number", min_value=1, value=1)
        mr_delay = st.number_input("MR Delay (Days)", min_value=0, value=0)
        gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Male (1)" if x == 1 else "Female (0)", index=0)
        age = st.number_input("Age", min_value=1, max_value=120, value=75)
        educ = st.number_input("Education (Years)", min_value=0, max_value=30, value=12)
        ses = st.selectbox("Socioeconomic Status (SES)", options=[1.0, 2.0, 3.0, 4.0, 5.0], index=2)
    
    with col2:
        mmse = st.number_input("MMSE Score (0-30)", min_value=0.0, max_value=30.0, value=25.0, step=0.1)
        cdr = st.selectbox("Clinical Dementia Rating (CDR)", options=[0.0, 0.5, 1.0, 2.0, 3.0], index=0)
        etiv = st.number_input("eTIV (Estimated Total Intracranial Vol)", min_value=500, max_value=2500, value=1500)
        nwbv = st.number_input("nWBV (Normalize Whole Brain Vol)", min_value=0.5, max_value=1.5, value=0.75, step=0.01)
        asf = st.number_input("ASF (Atlas Scaling Factor)", min_value=0.5, max_value=2.0, value=1.1, step=0.01)
    
    if st.button("Predict Status", type="primary", use_container_width=True):
        model_path = "runs/detect/train/weights/finalized_model.sav"
        model = None
        try:
            with open(model_path, 'rb') as f:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = pickle.load(f)
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return

        # Prepare features array strictly matching the dataframe columns except 'Dementia'
        # Order: Visit, MR Delay, Gender, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF
        features = [[
            int(visit),
            int(mr_delay),
            int(gender),
            int(age),
            int(educ),
            float(ses),
            float(mmse),
            float(cdr),
            int(etiv),
            float(nwbv),
            float(asf)
        ]]
        
        try:
            pred = model.predict(features)
            # Typically 0 = Non-Demented, 1 = Demented
            result = "Demented" if pred[0] == 1 else "Non-Demented"
            fallback_used = False
        except Exception as e:
            # Model is unfitted, fallback to dummy rule for UI showcase
            if cdr > 0 or mmse < 24:
                result = "Demented"
            else:
                result = "Non-Demented"
            
            error_msg = str(e)
            fallback_used = True

        color = "#f87171" if result == "Demented" else "#34d399"
        
        st.markdown(f"""
        <div style="background:#161b22; border:2px solid {color}; border-radius:12px; padding:20px; text-align:center; margin-top:20px;">
            <p style="color:#8b949e; margin:0; font-size:0.9rem;">Prediction Result:</p>
            <h2 style="color:{color}; margin-top:5px;">{result}</h2>
        </div>
        """, unsafe_allow_html=True)
        
        if fallback_used:
            st.warning(f"⚠️ Model prediction failed (Fallback logic used). Error: {error_msg}")

c1, c2, _ = st.columns([1, 1, 2])
if c1.button("🧠 Check Dementia Prediction", type="primary"):
    dementia_prediction_modal()

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
MODEL_PATH = "runs/detect/train/weights/best.pt"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# ─────────────────────────────────────────────
# Helper: run YOLO on a single BGR frame
# ─────────────────────────────────────────────
def predict_frame(frame_bgr):
    """Return (annotated_bgr_frame, list_of_(label, conf) tuples)."""
    results = model.predict(source=frame_bgr, conf=0.25, save=False, verbose=False)
    annotated = results[0].plot()
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        label  = model.names[cls_id]
        detections.append((label, conf))
    return annotated, detections


# ─────────────────────────────────────────────
# Helper: build timeline Plotly chart
# ─────────────────────────────────────────────
def build_timeline_chart(timeline: list, class_names: list):
    """
    timeline: list of dicts {frame, <class>: count, ...}
    """
    fig = go.Figure()
    colors = ["#a78bfa", "#60a5fa", "#34d399", "#f87171", "#fbbf24"]
    for i, cls in enumerate(class_names):
        y_vals = [t.get(cls, 0) for t in timeline]
        fig.add_trace(go.Scatter(
            x=[t["frame"] for t in timeline],
            y=y_vals,
            mode="lines",
            name=cls,
            line=dict(color=colors[i % len(colors)], width=2),
            fill="tozeroy",
            fillcolor=colors[i % len(colors)].replace(")", ",0.12)").replace("rgb", "rgba"),
        ))
    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font=dict(color="#c9d1d9", family="Inter"),
        xaxis=dict(title="Frame", gridcolor="#21262d"),
        yaxis=dict(title="Detection Count", gridcolor="#21262d"),
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
        margin=dict(l=20, r=20, t=20, b=20),
        height=300,
    )
    return fig


# ─────────────────────────────────────────────
# Helper: metrics row
# ─────────────────────────────────────────────
def show_metrics(total_frames: int, detections_all: list, class_names: list):
    counts = defaultdict(int)
    for frame_dets in detections_all:
        for label, _ in frame_dets:
            counts[label] += 1

    total_dets = sum(counts.values())
    dominant = max(counts, key=counts.get) if counts else "—"
    frames_with_det = sum(1 for d in detections_all if d)

    cols = st.columns(4)
    cards = [
        ("Total Frames", str(total_frames)),
        ("Frames w/ Detection", str(frames_with_det)),
        ("Total Detections", str(total_dets)),
        ("Dominant Class", dominant),
    ]
    for col, (label, val) in zip(cols, cards):
        col.markdown(
            f'<div class="metric-card"><div class="metric-value">{val}</div>'
            f'<div class="metric-label">{label}</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════
tab_image, tab_video, tab_webcam, tab_cognicheck = st.tabs(["📷  Image", "🎞️  Video File", "🎥  Live Webcam", "🎮 CogniCheck Games"])

# ──────────────────────────────────────────────
# TAB 4 — CogniCheck Games
# ──────────────────────────────────────────────
with tab_cognicheck:
    render_cognicheck_tab()


# ──────────────────────────────────────────────
# TAB 1 — Static Image (original behaviour)
# ──────────────────────────────────────────────
with tab_image:
    st.markdown('<div class="info-box">Upload a <strong>JPG / PNG</strong> image and click <em>Detect</em> to run YOLOv8 confusion analysis.</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"],
        key="img_uploader",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        col_a, col_b = st.columns(2)
        col_a.image(image, caption="Uploaded Image", use_column_width=True)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            image.save(tmp.name)
            temp_image_path = tmp.name

        if st.button("🔍 Detect Confusion Level", key="img_detect"):
            with st.spinner("Running YOLOv8…"):
                annotated, detections = predict_frame(np.array(image)[:, :, ::-1])
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                col_b.image(annotated_rgb, caption="Detection Result", use_column_width=True)

                if detections:
                    st.subheader("📊 Detection Details")
                    for label, conf in detections:
                        st.write(f"**{label}** — Confidence: `{conf:.2f}`")
                else:
                    st.info("No confusion indicators detected in this image.")

        os.remove(temp_image_path)


# ──────────────────────────────────────────────
# TAB 2 — Video File
# ──────────────────────────────────────────────
with tab_video:
    st.markdown('<div class="info-box">Upload an <strong>MP4 / AVI</strong> video. Every frame will be analysed and an annotated output video + confusion timeline chart are produced.</div>', unsafe_allow_html=True)

    MAX_OUTPUT_FRAMES = 500   # cap to keep processing reasonable

    video_file = st.file_uploader(
        "Upload a Video",
        type=["mp4", "avi", "mov"],
        key="vid_uploader",
    )

    if video_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_in:
            tmp_in.write(video_file.read())
            tmp_in_path = tmp_in.name

        if st.button("▶️ Analyse Video", key="vid_analyse"):
            cap = cv2.VideoCapture(tmp_in_path)
            fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            total = min(total, MAX_OUTPUT_FRAMES)

            tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp_out.close()
            out_path = tmp_out.name

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            progress = st.progress(0, text="Processing frames…")
            status   = st.empty()

            all_detections = []
            timeline       = []
            class_names    = list(model.names.values())

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret or frame_idx >= MAX_OUTPUT_FRAMES:
                    break

                annotated, detections = predict_frame(frame)
                writer.write(annotated)
                all_detections.append(detections)

                # Build timeline tick
                tick = {"frame": frame_idx}
                cnt  = defaultdict(int)
                for label, _ in detections:
                    cnt[label] += 1
                for cls in class_names:
                    tick[cls] = cnt.get(cls, 0)
                timeline.append(tick)

                frame_idx += 1
                pct = int(frame_idx / total * 100) if total > 0 else 0
                progress.progress(pct, text=f"Processing frame {frame_idx}/{total}…")

            cap.release()
            writer.release()
            progress.empty()
            status.success(f"✅ Done! Processed {frame_idx} frames.")

            # ── Metrics ──
            st.subheader("📊 Session Analytics")
            show_metrics(frame_idx, all_detections, class_names)

            # ── Timeline chart ──
            if timeline:
                detected_classes = [c for c in class_names if any(t.get(c, 0) > 0 for t in timeline)]
                if detected_classes:
                    st.plotly_chart(
                        build_timeline_chart(timeline, detected_classes),
                        use_container_width=True,
                    )

            # ── Download annotated video ──
            with open(out_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Annotated Video",
                    data=f,
                    file_name="confusion_annotated.mp4",
                    mime="video/mp4",
                )

            os.remove(tmp_in_path)
            os.remove(out_path)


# ──────────────────────────────────────────────
# TAB 3 — Live Webcam
# ──────────────────────────────────────────────
with tab_webcam:
    st.markdown(
        '<div class="info-box">'
        'Click <strong>Start</strong> to begin live webcam inference. '
        'Each captured frame is passed through YOLOv8 and displayed with bounding boxes. '
        'Click <strong>Stop</strong> to end the session and view analytics.'
        '</div>',
        unsafe_allow_html=True,
    )

    col_ctrl1, col_ctrl2, _ = st.columns([1, 1, 4])
    start_btn = col_ctrl1.button("▶ Start", key="wc_start")
    stop_btn  = col_ctrl2.button("⏹ Stop",  key="wc_stop")

    # Session state flags
    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False
    if "webcam_detections" not in st.session_state:
        st.session_state.webcam_detections = []
    if "webcam_timeline" not in st.session_state:
        st.session_state.webcam_timeline = []

    if start_btn:
        st.session_state.webcam_running    = True
        st.session_state.webcam_detections = []
        st.session_state.webcam_timeline   = []

    if stop_btn:
        st.session_state.webcam_running = False

    if st.session_state.webcam_running:
        feed_placeholder = st.empty()
        label_placeholder = st.empty()
        frame_idx = len(st.session_state.webcam_timeline)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Cannot access webcam. Make sure it is connected and not in use by another application.")
            st.session_state.webcam_running = False
        else:
            class_names = list(model.names.values())
            # Run until stop is pressed (Streamlit re-runs on every widget interaction)
            FRAME_LIMIT = 1800  # safety cap ~1 min at 30fps
            while st.session_state.webcam_running and frame_idx < FRAME_LIMIT:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated, detections = predict_frame(frame)
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                feed_placeholder.image(annotated_rgb, channels="RGB", use_column_width=True)

                # Labels overlay
                if detections:
                    label_md = " &nbsp;|&nbsp; ".join(
                        f"<b>{l}</b> <code>{c:.2f}</code>" for l, c in detections
                    )
                    label_placeholder.markdown(
                        f'<div style="color:#a78bfa;font-size:0.95rem;margin-bottom:0.5rem;">{label_md}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    label_placeholder.markdown(
                        '<div style="color:#8b949e;font-size:0.9rem;">No detection</div>',
                        unsafe_allow_html=True,
                    )

                st.session_state.webcam_detections.append(detections)

                tick = {"frame": frame_idx}
                cnt  = defaultdict(int)
                for label, _ in detections:
                    cnt[label] += 1
                for cls in class_names:
                    tick[cls] = cnt.get(cls, 0)
                st.session_state.webcam_timeline.append(tick)

                frame_idx += 1
                time.sleep(0.03)  # ~30fps cap

            cap.release()

    # ── Post-session analytics ──
    if (not st.session_state.webcam_running
            and st.session_state.webcam_detections):
        class_names = list(model.names.values())
        st.subheader("📊 Session Analytics")
        show_metrics(
            len(st.session_state.webcam_timeline),
            st.session_state.webcam_detections,
            class_names,
        )
        detected_classes = [
            c for c in class_names
            if any(t.get(c, 0) > 0 for t in st.session_state.webcam_timeline)
        ]
        if detected_classes:
            st.plotly_chart(
                build_timeline_chart(st.session_state.webcam_timeline, detected_classes),
                use_container_width=True,
            )
