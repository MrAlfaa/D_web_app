import sys
import os

# Add paths to sys.path
base_dir = os.path.dirname(__file__)
viduni_dir = os.path.join(base_dir, "viduni", "viduni")
facial_dir = os.path.join(base_dir, "Facial-Recognition-main", "Facial-Recognition-main")
action_dir = os.path.join(base_dir, "dementia_action", "dementia_action")

sys.path.append(viduni_dir)
sys.path.append(facial_dir)
sys.path.append(action_dir)

import streamlit as st
import cv2
import numpy as np
import av
import json
import pickle
import time
import queue
import sounddevice as sd
from scipy.io.wavfile import write
from resemblyzer import VoiceEncoder, preprocess_wav
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from PIL import Image
import tempfile
import plotly.graph_objects as go
from collections import defaultdict, deque
from ultralytics import YOLO
try:
    from tensorflow.keras.models import load_model
    ACTION_RECOGNITION_AVAILABLE = True
    ACTION_RECOGNITION_UNAVAILABLE_REASON = ""
except Exception as tf_import_error:
    load_model = None
    ACTION_RECOGNITION_AVAILABLE = False
    ACTION_RECOGNITION_UNAVAILABLE_REASON = str(tf_import_error)
import face_recognition
import pyttsx3
import threading

from cognicheck_ui import render_cognicheck_tab

def speak_recognition_result(name: str, description: str):
    """Speaks the person's name and memories aloud by spawning a separate Python process.
    This avoids Windows COM/audio conflicts that occur when pyttsx3 is used inside
    a Streamlit server background thread."""
    import subprocess, sys, json as _json

    # Build the full text to speak
    text = f"Hello! I recognise you. Your name is {name}."
    if description and description.strip():
        text += f" Here are some memories about you: {description.strip()}"

    # Inline Python script to speak — runs in its own process with its own COM context
    script = (
        "import pyttsx3, sys\n"
        "text = sys.argv[1]\n"
        "engine = pyttsx3.init()\n"
        "engine.setProperty('rate', 150)\n"
        "engine.setProperty('volume', 1.0)\n"
        "engine.say(text)\n"
        "engine.runAndWait()\n"
    )

    def _run():
        try:
            subprocess.run(
                [sys.executable, "-c", script, text],
                timeout=60,
                creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
            )
        except Exception as e:
            print(f"TTS subprocess error: {e}")

    threading.Thread(target=_run, daemon=True).start()

# ==============================================================================
# 0. STREAMLIT PAGE CONFIG
# ==============================================================================
st.set_page_config(page_title="Dementia Care System", page_icon="🧠", layout="wide")

REMINDER_APP_URL = "https://69ade202ed377274f3011ee9--chimerical-lokum-f744ed.netlify.app/"
ACTION_TAB_BASE_LABEL = "Action Recognition (Pose)"
ACTION_TAB_LABEL = (
    f"{ACTION_TAB_BASE_LABEL} [Unavailable]"
    if not ACTION_RECOGNITION_AVAILABLE
    else ACTION_TAB_BASE_LABEL
)

st.sidebar.title("🧠 Navigation")
app_mode = st.sidebar.radio("Go to:", [
    "Dashboard (Home)", 
    "Confusion Level Detection", 
    "Facial & Voice ID", 
    ACTION_TAB_LABEL,
    "Reminder System",
])

# ==============================================================================
# 1. FACIAL & VOICE ID HELPER FUNCTIONS & CLASSES
# ==============================================================================
DB_PATH = os.path.join(facial_dir, "face_db.pkl")
RECORDS_DIR = os.path.join(facial_dir, "records")
VOICE_DB_DIR = os.path.join(facial_dir, "voices")

os.makedirs(RECORDS_DIR, exist_ok=True)
os.makedirs(VOICE_DB_DIR, exist_ok=True)

@st.cache_resource
def get_voice_encoder():
    return VoiceEncoder()

def identify_voice(duration=5, fs=16000):
    try:
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        tmp_wav = os.path.join(facial_dir, "temp_test.wav")
        write(tmp_wav, fs, recording)
        
        encoder = get_voice_encoder()
        wav = preprocess_wav(tmp_wav)
        test_embedding = encoder.embed_utterance(wav)
        
        best_match = None
        best_score = -1
        
        for file in os.listdir(VOICE_DB_DIR):
            if file.endswith(".npy"):
                person = file.replace(".npy", "")
                embedding = np.load(os.path.join(VOICE_DB_DIR, file))
                score = np.dot(test_embedding, embedding)
                
                if score > best_score:
                    best_score = score
                    best_match = person
        
        if best_score > 0.70:
            return best_match, best_score
    except Exception as e:
        st.error(f"Voice Error: {e}")
    return None, 0

def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            try:
                return pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                return {}
    return {}

def save_db(db):
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)

def load_person_record(name):
    person_dir = os.path.join(RECORDS_DIR, name)
    json_path = os.path.join(person_dir, "memories.json")
    # Also check the nested directory structure if it exists:
    if not os.path.exists(json_path):
        alt_path = os.path.join(facial_dir, "records", name, "memories.json")
        if os.path.exists(alt_path):
            json_path = alt_path

    description = ""
    photos = []
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
            description = data.get("description", "")
            photos = data.get("photos", [])
    return description, photos

class RecognitionProcessor(VideoProcessorBase):
    def __init__(self):
        self.db = load_db()
        self.result_queue = queue.Queue()

    def recv(self, frame: av.VideoFrame):
        img = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        for (top, right, bottom, left), encoding in zip(locations, encodings):
            name = "Unknown"
            best_distance = 1.0

            for person, data in self.db.items():
                for stored_encoding in data["embeddings"]:
                    distance = np.linalg.norm(stored_encoding - encoding)
                    if distance < best_distance:
                        best_distance = distance
                        name = person

            if best_distance > 0.48: 
                name = "Unknown"

            if name != "Unknown":
                self.result_queue.put(name)

            cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(img, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

class RegisterProcessor(VideoProcessorBase):
    def __init__(self):
        self.name = ""
        self.db = load_db()
        self.embeddings = []
        self.max_images = 12
        self.diversity_threshold = 0.35
        self.last_capture_time = 0
        self.capture_cooldown = 0.8

    def is_diverse(self, new_embedding):
        if not self.embeddings: return True
        return all(np.linalg.norm(emb - new_embedding) > self.diversity_threshold for emb in self.embeddings)

    def recv(self, frame: av.VideoFrame):
        img = frame.to_ndarray(format="bgr24")

        if not getattr(self, "name", ""):
            cv2.putText(img, "Please enter name to capture", (30, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        if len(locations) == 1 and len(self.embeddings) < self.max_images:
            if time.time() - self.last_capture_time > self.capture_cooldown:
                new_emb = encodings[0]
                if self.is_diverse(new_emb):
                    self.embeddings.append(new_emb)
                    self.last_capture_time = time.time()

        if len(self.embeddings) >= self.max_images:
            if self.name not in self.db: self.db[self.name] = {"embeddings": []}
            self.db[self.name]["embeddings"] = self.embeddings
            save_db(self.db)

        for (top, right, bottom, left) in locations:
            cv2.rectangle(img, (left, top), (right, bottom), (255, 0, 0), 2)
        
        cv2.putText(img, f"Captured: {len(self.embeddings)}/{self.max_images}", (30, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ==============================================================================
# 2. CONFUSION DETECTION HELPER FUNCTIONS (VIDUNI)
# ==============================================================================
CONFUSION_MODEL_PATH = os.path.abspath(os.path.join(viduni_dir, "runs", "detect", "train", "weights", "best.pt"))

@st.cache_resource
def load_confusion_model():
    return YOLO(CONFUSION_MODEL_PATH)

def predict_frame_conf(frame_bgr, conf_model):
    results = conf_model.predict(source=frame_bgr, conf=0.25, save=False, verbose=False)
    annotated = results[0].plot()
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        label  = conf_model.names[cls_id]
        detections.append((label, conf))
    return annotated, detections

def build_timeline_chart(timeline: list, class_names: list):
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
            f'<div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 1.2rem; text-align: center;">'
            f'<div style="font-size: 2rem; font-weight: 700; color: #a78bfa;">{val}</div>'
            f'<div style="font-size: 0.8rem; color: #8b949e; margin-top: 0.2rem;">{label}</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)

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
        model_path = os.path.abspath(os.path.join(viduni_dir, "runs", "detect", "train", "weights", "finalized_model.sav"))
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

        features = [[
            int(visit), int(mr_delay), int(gender), int(age), int(educ), float(ses),
            float(mmse), float(cdr), int(etiv), float(nwbv), float(asf)
        ]]
        
        try:
            pred = model.predict(features)
            result = "Demented" if pred[0] == 1 else "Non-Demented"
            fallback_used = False
        except Exception as e:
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

# ==============================================================================
# 3. ACTION RECOGNITION HELPER FUNCTIONS (POSE)
# ==============================================================================
ACTION_MODEL_PATH = os.path.abspath(os.path.join(action_dir, "action_lstm_model.keras"))
POSE_MODEL_PATH = os.path.abspath(os.path.join(action_dir, "yolov8n-pose.pt"))
ACTION_INCIDENT_DIR = os.path.abspath(os.path.join(action_dir, "action_incidents"))
FALLBACK_INCIDENT_LABEL = "Fall-back detected: dementia person"
FALLBACK_INCIDENT_COOLDOWN_SECONDS = 15.0
INCIDENT_FRAME_BUFFER_SECONDS = 4.0
INCIDENT_POST_CAPTURE_SECONDS = 2.0
INCIDENT_CLIP_FPS = 10.0

@st.cache_resource
def load_action_models():
    if not ACTION_RECOGNITION_AVAILABLE or load_model is None:
        raise RuntimeError(
            "TensorFlow is unavailable for Action Recognition. "
            f"Reason: {ACTION_RECOGNITION_UNAVAILABLE_REASON}"
        )
    pose_model = YOLO(POSE_MODEL_PATH)
    lstm_model = load_model(ACTION_MODEL_PATH)
    return pose_model, lstm_model
    
action_labels = ["Fall Down", "Lying Down", "Sit down", "Sitting", "Stand up", "Standing", "Walking"]

BEHAVIOR_WINDOW_SECONDS = 120
MOVEMENT_DEADBAND = 0.018
WALKING_ACTIONS = {"Walking"}
SIT_ACTIONS = {"Sit down", "Sitting"}
STAND_ACTIONS = {"Stand up", "Standing"}
LYING_ACTIONS = {"Lying Down", "Fall Down"}


def get_body_center_from_keypoints(kpts):
    """Return a normalized body center from YOLO pose keypoints."""
    if kpts is None or len(kpts) == 0:
        return None

    preferred_groups = ([11, 12], [5, 6])
    for group in preferred_groups:
        points = [
            kpts[idx]
            for idx in group
            if idx < len(kpts)
            and np.all(np.isfinite(kpts[idx]))
            and not np.allclose(kpts[idx], 0)
        ]
        if points:
            center = np.mean(points, axis=0)
            return float(center[0]), float(center[1])

    valid_points = [
        point
        for point in kpts
        if np.all(np.isfinite(point)) and not np.allclose(point, 0)
    ]
    if not valid_points:
        return None

    center = np.mean(valid_points, axis=0)
    return float(center[0]), float(center[1])


def action_duration(history, target_actions, now):
    if len(history) < 2:
        return 0.0

    duration = 0.0
    items = list(history)
    for idx, item in enumerate(items):
        next_time = items[idx + 1]["timestamp"] if idx + 1 < len(items) else now
        delta = max(0.0, min(next_time - item["timestamp"], 1.0))
        if item.get("action") in target_actions:
            duration += delta
    return duration


def count_direction_changes(history):
    last_sign = 0
    changes = 0
    previous_center = None

    for item in history:
        center = item.get("center")
        if center is None:
            continue
        if previous_center is None:
            previous_center = center
            continue

        dx = center[0] - previous_center[0]
        previous_center = center
        if abs(dx) < MOVEMENT_DEADBAND:
            continue

        sign = 1 if dx > 0 else -1
        if last_sign and sign != last_sign:
            changes += 1
        last_sign = sign

    return changes


def count_sit_stand_repetitions(history):
    previous_state = None
    repetitions = 0

    for item in history:
        action = item.get("action")
        if action in SIT_ACTIONS:
            state = "sit"
        elif action in STAND_ACTIONS:
            state = "stand"
        else:
            continue

        if previous_state and state != previous_state:
            repetitions += 1
        previous_state = state

    return repetitions


def exit_zone_duration(history, now, margin):
    duration = 0.0
    items = list(history)
    for idx, item in enumerate(items):
        center = item.get("center")
        if center is None:
            continue
        x_pos = center[0]
        if margin <= x_pos <= 1 - margin:
            continue
        if item.get("action") not in WALKING_ACTIONS and item.get("action") not in STAND_ACTIONS:
            continue

        next_time = items[idx + 1]["timestamp"] if idx + 1 < len(items) else now
        duration += max(0.0, min(next_time - item["timestamp"], 1.0))
    return duration


def lying_after_fall_duration(history, now):
    last_fall_time = None
    for item in history:
        if item.get("action") == "Fall Down":
            last_fall_time = item["timestamp"]

    if last_fall_time is None:
        return 0.0

    return action_duration(
        deque(item for item in history if item["timestamp"] >= last_fall_time),
        LYING_ACTIONS,
        now,
    )


def analyze_wandering_risk(history, now, last_pose_time, monitor_exit_zone, exit_margin):
    if last_pose_time is None or now - last_pose_time > 2.0:
        return {
            "risk": "No reliable pose",
            "reason": "No reliable pose detected.",
            "walking_duration": 0.0,
            "direction_change_count": 0,
            "pacing_score": 0,
            "sit_stand_repetition_count": 0,
            "long_lying_after_fall": 0.0,
            "exit_zone_time": 0.0,
        }

    if len(history) < 5:
        return {
            "risk": "Low",
            "reason": "Collecting pose history for behavior analysis.",
            "walking_duration": 0.0,
            "direction_change_count": 0,
            "pacing_score": 0,
            "sit_stand_repetition_count": 0,
            "long_lying_after_fall": 0.0,
            "exit_zone_time": 0.0,
        }

    walking_duration = action_duration(history, WALKING_ACTIONS, now)
    direction_changes = count_direction_changes(history)
    sit_stand_count = count_sit_stand_repetitions(history)
    lying_duration = lying_after_fall_duration(history, now)
    exit_time = exit_zone_duration(history, now, exit_margin) if monitor_exit_zone else 0.0
    pacing_score = min(
        100,
        int(direction_changes * 6 + walking_duration * 1.5 + sit_stand_count * 5 + exit_time * 4),
    )

    high_reasons = []
    medium_reasons = []
    if lying_duration >= 20:
        high_reasons.append(f"lying after fall for {lying_duration:.0f}s")
    elif lying_duration >= 10:
        medium_reasons.append(f"lying after fall for {lying_duration:.0f}s")

    if walking_duration >= 20 and direction_changes >= 10:
        high_reasons.append(
            f"pacing for {walking_duration:.0f}s with {direction_changes} direction changes"
        )
    elif walking_duration >= 12 and direction_changes >= 5:
        medium_reasons.append(
            f"repeated walking with {direction_changes} direction changes"
        )

    if sit_stand_count >= 8:
        high_reasons.append(f"{sit_stand_count} sit-stand repetitions")
    elif sit_stand_count >= 4:
        medium_reasons.append(f"{sit_stand_count} sit-stand repetitions")

    if exit_time >= 12:
        high_reasons.append(f"near exit zone for {exit_time:.0f}s")
    elif exit_time >= 6:
        medium_reasons.append(f"near exit zone for {exit_time:.0f}s")

    if high_reasons:
        risk = "High"
        reason = "; ".join(high_reasons)
    elif medium_reasons:
        risk = "Medium"
        reason = "; ".join(medium_reasons)
    else:
        risk = "Low"
        reason = "No sustained wandering or restlessness pattern detected."

    return {
        "risk": risk,
        "reason": reason,
        "walking_duration": walking_duration,
        "direction_change_count": direction_changes,
        "pacing_score": pacing_score,
        "sit_stand_repetition_count": sit_stand_count,
        "long_lying_after_fall": lying_duration,
        "exit_zone_time": exit_time,
    }


def add_behavior_event(event_log, risk, action, reason, now):
    if risk not in {"Medium", "High"}:
        return

    last_event = event_log[-1] if event_log else None
    if last_event and last_event["Risk"] == risk and now - last_event["_timestamp"] < 10:
        return

    event_log.append(
        {
            "_timestamp": now,
            "Time": time.strftime("%H:%M:%S"),
            "Risk": risk,
            "Action": action or "Unknown",
            "Reason": reason,
        }
    )
    del event_log[:-10]


def ensure_action_incident_dir():
    os.makedirs(ACTION_INCIDENT_DIR, exist_ok=True)
    return ACTION_INCIDENT_DIR


def make_fallback_incident_id(now):
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    milliseconds = int((now - int(now)) * 1000)
    return f"fallback_{timestamp}_{milliseconds:03d}"


def draw_fallback_incident_label(frame):
    labeled_frame = frame.copy()
    cv2.rectangle(labeled_frame, (0, 0), (640, 72), (0, 0, 120), -1)
    cv2.putText(
        labeled_frame,
        FALLBACK_INCIDENT_LABEL,
        (12, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    return labeled_frame


def normalize_incident_frames(frame_buffer, fall_frame):
    frames = []
    for _, frame in list(frame_buffer):
        if frame is not None:
            frames.append(frame.copy())
    if fall_frame is not None:
        frames.append(fall_frame.copy())
    if not frames:
        raise ValueError("Cannot save a fall-back incident without video frames.")
    return frames


def write_incident_clip(clip_path, frames, fps=INCIDENT_CLIP_FPS):
    first_frame = frames[0]
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        clip_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create incident video clip: {clip_path}")

    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()


def incident_metadata_to_dashboard_row(metadata):
    return {
        "Id": metadata["id"],
        "Time": metadata["display_time"],
        "Label": metadata["label"],
        "Action": metadata["detected_action"],
        "Confidence": f"{float(metadata['confidence']):.2f}",
        "Reason": metadata["reason"],
        "SnapshotPath": metadata["snapshot_path"],
        "ClipPath": metadata["clip_path"],
        "MetadataPath": metadata["metadata_path"],
        "_timestamp": metadata["timestamp"],
    }


def save_fallback_incident(
    frame_buffer,
    fall_frame,
    detected_action,
    confidence,
    reason,
    now=None,
):
    now = time.time() if now is None else now
    incident_dir = ensure_action_incident_dir()
    incident_id = make_fallback_incident_id(now)
    snapshot_path = os.path.join(incident_dir, f"{incident_id}.jpg")
    clip_path = os.path.join(incident_dir, f"{incident_id}.mp4")
    metadata_path = os.path.join(incident_dir, f"{incident_id}.json")

    labeled_fall_frame = draw_fallback_incident_label(fall_frame)
    if not cv2.imwrite(snapshot_path, labeled_fall_frame):
        raise RuntimeError(f"Could not save incident snapshot: {snapshot_path}")

    frames = normalize_incident_frames(frame_buffer, labeled_fall_frame)
    write_incident_clip(clip_path, frames)

    metadata = {
        "id": incident_id,
        "timestamp": now,
        "display_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "label": FALLBACK_INCIDENT_LABEL,
        "detected_action": detected_action,
        "confidence": float(confidence),
        "reason": reason or "Fall Down action detected.",
        "snapshot_path": snapshot_path,
        "clip_path": clip_path,
        "metadata_path": metadata_path,
    }
    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    return incident_metadata_to_dashboard_row(metadata)


def load_recent_fallback_incidents(limit=5):
    if not os.path.isdir(ACTION_INCIDENT_DIR):
        return []

    incidents = []
    for filename in os.listdir(ACTION_INCIDENT_DIR):
        if not filename.endswith(".json"):
            continue
        metadata_path = os.path.join(ACTION_INCIDENT_DIR, filename)
        try:
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
            metadata["metadata_path"] = metadata_path
            incidents.append(incident_metadata_to_dashboard_row(metadata))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue

    incidents.sort(key=lambda item: item["_timestamp"], reverse=True)
    return incidents[:limit]


def render_recent_fallback_incidents(limit=3):
    incidents = load_recent_fallback_incidents(limit=limit)

    st.subheader("Recent Fall-Back Incidents")
    if not incidents:
        st.caption("No fall-back incidents captured yet.")
        return

    for incident in incidents:
        st.markdown(f"**{incident['Label']}**")
        preview_col, detail_col = st.columns([1, 2])
        snapshot_path = incident["SnapshotPath"]
        clip_path = incident["ClipPath"]

        if os.path.exists(snapshot_path):
            preview_col.image(snapshot_path, caption=incident["Time"], use_column_width=True)
        else:
            preview_col.warning("Snapshot file is missing.")

        detail_col.write(f"Action: {incident['Action']}")
        detail_col.write(f"Confidence: {incident['Confidence']}")
        detail_col.write(f"Reason: {incident['Reason']}")

        if os.path.exists(clip_path):
            detail_col.video(clip_path)
            with open(clip_path, "rb") as clip_file:
                detail_col.download_button(
                    "Download evidence clip",
                    data=clip_file,
                    file_name=f"{incident['Id']}.mp4",
                    mime="video/mp4",
                    key=f"download_{incident['Id']}",
                )
        else:
            detail_col.warning("Evidence clip file is missing.")


# ==============================================================================
# ROUTING & UI RENDER
# ==============================================================================
if app_mode == "Reminder System":
    st.title("🔔 Reminder System")
    st.markdown(
        "Click the button below if the page didn't open automatically.",
    )
    st.link_button("Open Reminder System ↗", REMINDER_APP_URL, use_container_width=False)
    # Auto-open in new tab via JS injection
    st.markdown(
        f"""
        <script>
            window.open("{REMINDER_APP_URL}", "_blank");
        </script>
        """,
        unsafe_allow_html=True,
    )

elif app_mode == "Dashboard (Home)":
    st.title("Dementia Care System Dashboard")
    st.markdown("""
        **Welcome.** This integrated dashboard provides tools for:
        
        * **Confusion Level Detection**: Analyze images, video, or webcam to detect confusion in patients. Includes a game section for tests.
        * **Facial & Voice ID**: Register and recognize known people to aid memory retrieval.
        * **Action Recognition**: Monitor physical actions via webcam to detect activities like falling, walking, or sitting.
        
        **Select a tool from the sidebar to begin.**
    """)
    st.image("https://www.alzheimers.org.uk/sites/default/files/styles/landscape_16_9_1920x1080/public/2020-03/Brain%20graphic%20blue%20background.jpg", width=600)
    render_recent_fallback_incidents(limit=3)

elif app_mode == ACTION_TAB_LABEL:
    st.title("🏃 Action Recognition (Pose)")
    st.markdown("Real-time YOLOv8 + LSTM action recognition. Supports: " + ", ".join(action_labels))
    if not ACTION_RECOGNITION_AVAILABLE:
        st.error("Action Recognition is currently unavailable on this machine.")
        st.caption(f"TensorFlow could not be loaded: {ACTION_RECOGNITION_UNAVAILABLE_REASON}")
        st.info("Other tabs remain available. Re-enable TensorFlow runtime to use this tab.")
        st.stop()

    st.info(
        "Novelty mode: pose-based wandering and restlessness early-warning for pacing, "
        "repeated movement, exit-zone risk, and long lying after a fall."
    )

    if "action_event_log" not in st.session_state:
        st.session_state.action_event_log = []
    if "last_fallback_incident_time" not in st.session_state:
        st.session_state.last_fallback_incident_time = 0.0
    
    col_ctrl1, col_ctrl2, col_ctrl3, _ = st.columns([1, 1, 2, 3])
    start_btn = col_ctrl1.button("▶ Start", key="action_start")
    stop_btn  = col_ctrl2.button("⏹ Stop",  key="action_stop")
    monitor_exit_zone = col_ctrl3.checkbox("Monitor exit-zone risk", value=True)
    exit_zone_margin = st.slider(
        "Exit-zone width at left/right frame edge",
        min_value=0.05,
        max_value=0.30,
        value=0.15,
        step=0.05,
    )
    
    if "action_running" not in st.session_state:
        st.session_state.action_running = False
        
    if start_btn:
        st.session_state.action_running = True
    if stop_btn:
        st.session_state.action_running = False
        
    if st.session_state.action_running:
        st_frame = st.empty()
        metric_cols = st.columns(4)
        current_action_metric = metric_cols[0].empty()
        risk_metric = metric_cols[1].empty()
        pacing_metric = metric_cols[2].empty()
        direction_metric = metric_cols[3].empty()
        reason_placeholder = st.empty()
        detail_placeholder = st.empty()
        event_log_placeholder = st.empty()

        try:
            pose_model, lstm_model = load_action_models()
        except Exception as e:
            st.error(f"Failed to load action models: {e}")
            st.session_state.action_running = False
            st.stop()

        sequence = []
        behavior_history = deque()
        current_action = "Unknown"
        current_confidence = 0.0
        last_pose_time = None
        SEQUENCE_LENGTH = 30
        THRESHOLD = 0.6
        incident_frame_buffer = deque(
            maxlen=max(1, int(INCIDENT_FRAME_BUFFER_SECONDS * INCIDENT_CLIP_FPS))
        )
        pending_fallback_incident = None
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access webcam.")
            st.session_state.action_running = False
        else:
            try:
                while st.session_state.action_running:
                    ret, frame = cap.read()
                    if not ret: break
                    
                    frame_resized = cv2.resize(frame, (640, 480))
                    results = pose_model(frame_resized, verbose=False)
                    
                    if results[0].keypoints is not None:
                        kpts = results[0].keypoints.xy
                        if len(kpts) > 0:
                            kpts = kpts[0].cpu().numpy()
                            # Normalize
                            kpts[:, 0] /= 640
                            kpts[:, 1] /= 480
                            body_center = get_body_center_from_keypoints(kpts)
                            now = time.time()
                            if body_center is not None:
                                last_pose_time = now
                            
                            sequence.append(kpts.flatten())
                            sequence = sequence[-SEQUENCE_LENGTH:]
                            
                            if len(sequence) == SEQUENCE_LENGTH:
                                input_data = np.expand_dims(sequence, axis=0)
                                res = lstm_model.predict(input_data, verbose=0)[0]
                                current_confidence = float(np.max(res))
                                
                                if current_confidence > THRESHOLD:
                                    current_action = action_labels[np.argmax(res)]
                                    
                                    cv2.putText(
                                        frame_resized,
                                        f"{current_action} ({current_confidence:.2f})",
                                        (10, 40),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        1,
                                        (0, 255, 0),
                                        2
                                    )
                                else:
                                    current_action = "Unknown"

                            if body_center is not None:
                                behavior_history.append(
                                    {
                                        "timestamp": now,
                                        "center": body_center,
                                        "action": current_action,
                                        "confidence": current_confidence,
                                    }
                                )
                                while (
                                    behavior_history
                                    and now - behavior_history[0]["timestamp"] > BEHAVIOR_WINDOW_SECONDS
                                ):
                                    behavior_history.popleft()
                                    
                    annotated_frame = results[0].plot()
                    now = time.time()
                    behavior = analyze_wandering_risk(
                        behavior_history,
                        now,
                        last_pose_time,
                        monitor_exit_zone,
                        exit_zone_margin,
                    )
                    add_behavior_event(
                        st.session_state.action_event_log,
                        behavior["risk"],
                        current_action,
                        behavior["reason"],
                        now,
                    )

                    risk_color = {
                        "High": (0, 0, 255),
                        "Medium": (0, 165, 255),
                        "Low": (0, 180, 0),
                        "No reliable pose": (160, 160, 160),
                    }.get(behavior["risk"], (160, 160, 160))
                    cv2.putText(
                        annotated_frame,
                        f"Wandering risk: {behavior['risk']}",
                        (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        risk_color,
                        2,
                    )
                    if current_action != "Unknown":
                        cv2.putText(
                            annotated_frame,
                            f"{current_action} ({current_confidence:.2f})",
                            (10, 115),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                        )
                    if current_action == "Fall Down":
                        annotated_frame = draw_fallback_incident_label(annotated_frame)

                    current_action_metric.metric(
                        "Current action",
                        current_action,
                        f"{current_confidence:.2f} confidence",
                    )
                    risk_metric.metric("Risk level", behavior["risk"])
                    pacing_metric.metric("Pacing score", behavior["pacing_score"])
                    direction_metric.metric(
                        "Direction changes",
                        behavior["direction_change_count"],
                    )

                    if behavior["risk"] == "High":
                        reason_placeholder.error(behavior["reason"])
                    elif behavior["risk"] == "Medium":
                        reason_placeholder.warning(behavior["reason"])
                    else:
                        reason_placeholder.info(behavior["reason"])

                    detail_placeholder.caption(
                        "Walking: "
                        f"{behavior['walking_duration']:.0f}s | "
                        f"Sit-stand repetitions: {behavior['sit_stand_repetition_count']} | "
                        f"Lying after fall: {behavior['long_lying_after_fall']:.0f}s | "
                        f"Exit-zone time: {behavior['exit_zone_time']:.0f}s"
                    )

                    incident_frame_buffer.append((now, annotated_frame.copy()))
                    fall_detected = (
                        current_action == "Fall Down"
                        and current_confidence >= THRESHOLD
                    )
                    cooldown_elapsed = (
                        now - st.session_state.last_fallback_incident_time
                        >= FALLBACK_INCIDENT_COOLDOWN_SECONDS
                    )
                    if (
                        fall_detected
                        and cooldown_elapsed
                        and pending_fallback_incident is None
                    ):
                        pending_fallback_incident = {
                            "triggered_at": now,
                            "fall_frame": annotated_frame.copy(),
                            "detected_action": current_action,
                            "confidence": current_confidence,
                            "reason": behavior["reason"],
                            "frames": list(incident_frame_buffer),
                        }

                    if pending_fallback_incident is not None:
                        if now > pending_fallback_incident["triggered_at"]:
                            pending_fallback_incident["frames"].append(
                                (now, annotated_frame.copy())
                            )

                        if (
                            now - pending_fallback_incident["triggered_at"]
                            >= INCIDENT_POST_CAPTURE_SECONDS
                        ):
                            try:
                                saved_incident = save_fallback_incident(
                                    pending_fallback_incident["frames"],
                                    pending_fallback_incident["fall_frame"],
                                    pending_fallback_incident["detected_action"],
                                    pending_fallback_incident["confidence"],
                                    pending_fallback_incident["reason"],
                                    pending_fallback_incident["triggered_at"],
                                )
                                st.session_state.last_fallback_incident_time = now
                                st.session_state.action_event_log.append(
                                    {
                                        "_timestamp": now,
                                        "Time": time.strftime("%H:%M:%S"),
                                        "Risk": "High",
                                        "Action": saved_incident["Action"],
                                        "Reason": f"{saved_incident['Label']} saved to dashboard.",
                                    }
                                )
                                del st.session_state.action_event_log[:-10]
                            except Exception as incident_error:
                                st.warning(
                                    f"Fall-back incident capture failed: {incident_error}"
                                )
                                st.session_state.last_fallback_incident_time = now
                            finally:
                                pending_fallback_incident = None

                    event_rows = [
                        {key: value for key, value in row.items() if key != "_timestamp"}
                        for row in reversed(st.session_state.action_event_log)
                    ]
                    if event_rows:
                        event_log_placeholder.dataframe(event_rows, use_container_width=True)
                    else:
                        event_log_placeholder.caption("No medium/high risk events recorded yet.")

                    st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
                    time.sleep(0.01)
            finally:
                if pending_fallback_incident is not None:
                    try:
                        save_fallback_incident(
                            pending_fallback_incident["frames"],
                            pending_fallback_incident["fall_frame"],
                            pending_fallback_incident["detected_action"],
                            pending_fallback_incident["confidence"],
                            pending_fallback_incident["reason"],
                            pending_fallback_incident["triggered_at"],
                        )
                    except Exception as incident_error:
                        st.warning(f"Fall-back incident capture failed: {incident_error}")
                cap.release()
    elif st.session_state.action_event_log:
        event_rows = [
            {key: value for key, value in row.items() if key != "_timestamp"}
            for row in reversed(st.session_state.action_event_log)
        ]
        st.subheader("Recent wandering/restlessness alerts")
        st.dataframe(event_rows, use_container_width=True)

elif app_mode == "Facial & Voice ID":
    st.title("🧠 Memory-Based Recognition (Face & Voice)")
    
    st.sidebar.markdown("---")
    tts_enabled = st.sidebar.checkbox("🔊 Speak on Recognition", value=True)

    if "identified_people" not in st.session_state:
        st.session_state.identified_people = set()

    if "selected_person" not in st.session_state:
        st.session_state.selected_person = None

    mode = st.radio("Navigation", ["Identify Mode", "Register New Person"], horizontal=True)

    if mode == "Identify Mode":
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("Click the button below — it will open your camera for **10 seconds** to scan your face, then listen for **5 seconds** to recognise your voice.")

            if st.button("🔍 Identify Person (Face + Voice)", use_container_width=True, type="primary"):
                face_matches = {}
                voice_name   = None
                voice_score  = 0.0
                db           = load_db()

                # ── Phase 1: Live camera face scan (3 seconds) ──────────────────
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error("❌ Cannot access webcam.")
                else:
                    frame_placeholder = st.empty()
                    status_placeholder = st.empty()
                    scan_end = time.time() + 10

                    while time.time() < scan_end:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                        # Face recognition on current frame
                        locations = face_recognition.face_locations(rgb)
                        encodings = face_recognition.face_encodings(rgb, locations)

                        for (top, right, bottom, left), encoding in zip(locations, encodings):
                            name = "Unknown"
                            best_dist = 1.0
                            for person, data in db.items():
                                for stored_enc in data["embeddings"]:
                                    dist = np.linalg.norm(stored_enc - encoding)
                                    if dist < best_dist:
                                        best_dist = dist
                                        name = person
                            if best_dist > 0.48:
                                name = "Unknown"

                            if name != "Unknown":
                                face_matches[name] = face_matches.get(name, 0) + 1

                            # Draw box on frame
                            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                            cv2.putText(frame, name, (left, top - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                        remaining = max(0, int(scan_end - time.time()) + 1)
                        cv2.putText(frame, f"Scanning face... {remaining}s", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
                        frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                                channels="RGB", use_container_width=True)

                    cap.release()
                    frame_placeholder.empty()
                    status_placeholder.empty()

                # ── Phase 2: Voice recording (5 seconds) ────────────────────────
                with st.spinner("🎤 Listening for 5 seconds — please speak now…"):
                    voice_name, voice_score = identify_voice()

                # ── Phase 3: Merge & display result ─────────────────────────────
                for name in face_matches:
                    st.session_state.identified_people.add(name)
                if voice_name:
                    st.session_state.identified_people.add(voice_name)

                best_face = max(face_matches, key=face_matches.get) if face_matches else None
                methods   = []
                if best_face:
                    methods.append(f"👤 **Face** → {best_face} ({face_matches[best_face]} frame(s))")
                if voice_name:
                    methods.append(f"🎤 **Voice** → {voice_name} (conf: {voice_score:.2f})")

                if methods:
                    final = voice_name if voice_name else best_face
                    st.success(f"✅ Identified as **{final}**")
                    for m in methods:
                        st.markdown(f"&nbsp;&nbsp;&nbsp;{m}", unsafe_allow_html=True)
                        
                    if tts_enabled:
                        desc, _ = load_person_record(final)
                        speak_recognition_result(final, desc)
                else:
                    st.warning("⚠️ Could not identify via face or voice. Unknown person.")

        with col2:
            st.subheader("Detected Persons")
            list_container = st.container()

            with list_container:
                if not st.session_state.identified_people:
                    st.info("No one identified yet.")
                else:
                    for person in sorted(list(st.session_state.identified_people)):
                        if st.button(f"View Memories: {person}", key=f"btn_fixed_{person}"):
                            st.session_state.selected_person = person
                            st.rerun()

                if st.button("Clear History", key="clear_history"):
                    st.session_state.identified_people = set()
                    st.rerun()

        if st.session_state.selected_person:
            st.divider()
            sel = st.session_state.selected_person
            st.header(f"Memory Log: {sel}")
            desc, photos = load_person_record(sel)
            
            c1, c2 = st.columns([1, 2])
            with c1:
                st.subheader("Description")
                st.write(desc if desc else "No description available.")
            with c2:
                st.subheader("Photos")
                if photos:
                    cols = st.columns(3)
                    for idx, photo in enumerate(photos):
                        if os.path.exists(photo):
                            cols[idx % 3].image(photo, use_container_width=True)
            
            if st.button("Close Profile", key="close_profile"):
                st.session_state.selected_person = None
                st.rerun()
                


    else:
        st.header("Register New Identity")
        name = st.text_input("Full Name")
        description = st.text_area("Write down memories or details")
        uploaded_photos = st.file_uploader("Upload memory photos", type=["jpg", "png", "jpeg"], accept_multiple_files=True)

        st.subheader("Step 1: Face Registration")
        req_ctx = webrtc_streamer(
            key="register",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=RegisterProcessor,
            media_stream_constraints={"video": True, "audio": False},
        )
        if req_ctx and req_ctx.video_processor:
            req_ctx.video_processor.name = name

        st.subheader("Step 2: Voice Registration")
        if st.button("🎤 Record Voice Sample (5s)"):
            if not name:
                st.error("Please enter a Full Name first.")
            else:
                with st.spinner("Speak now..."):
                    fs = 16000
                    recording = sd.rec(int(5 * fs), samplerate=fs, channels=1)
                    sd.wait()
                    tmp_wav = os.path.join(facial_dir, "temp_reg.wav")
                    write(tmp_wav, fs, recording)
                    
                    encoder = get_voice_encoder()
                    wav = preprocess_wav(tmp_wav)
                    embedding = encoder.embed_utterance(wav)
                    np.save(os.path.join(VOICE_DB_DIR, f"{name}.npy"), embedding)
                    st.success(f"Voice for {name} recorded!")

        if st.button("Finalize & Save Records"):
            if not name:
                st.error("Please enter a Full Name first.")
            else:
                person_dir = os.path.join(RECORDS_DIR, name)
                os.makedirs(person_dir, exist_ok=True)
                photo_paths = []
                for file in uploaded_photos:
                    file_path = os.path.join(person_dir, file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                    photo_paths.append(file_path)

                data = {"description": description, "photos": photo_paths}
                with open(os.path.join(person_dir, "memories.json"), "w") as f:
                    json.dump(data, f, indent=4)
                st.success(f"Records for {name} saved successfully!")

elif app_mode == "Confusion Level Detection":
    st.markdown("<h2>🧠 Confusion Level Detection</h2>", unsafe_allow_html=True)
    st.markdown("Real-time student confusion analysis. Upload an image, video clip, or start your webcam.")

    conf_model = load_confusion_model()

    c1, _, _ = st.columns([1, 1, 2])
    if c1.button("🧠 Check Dementia Prediction", type="primary"):
        dementia_prediction_modal()

    st.markdown("<br>", unsafe_allow_html=True)
    
    tab_image, tab_video, tab_webcam, tab_cognicheck = st.tabs(["📷 Image", "🎞️ Video File", "🎥 Live Webcam", "🎮 CogniCheck Games"])

    with tab_cognicheck:
        render_cognicheck_tab()

    with tab_image:
        st.info("Upload a JPG / PNG image to run YOLOv8 analysis.")
        uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"], key="img_uploader")

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            col_a, col_b = st.columns(2)
            col_a.image(image, caption="Uploaded Image", use_column_width=True)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                image.save(tmp.name)
                temp_image_path = tmp.name

            if st.button("🔍 Detect Confusion Level", key="img_detect"):
                with st.spinner("Running YOLOv8…"):
                    annotated, detections = predict_frame_conf(np.array(image)[:, :, ::-1], conf_model)
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    col_b.image(annotated_rgb, caption="Detection Result", use_column_width=True)

                    if detections:
                        st.subheader("📊 Detection Details")
                        for label, conf in detections:
                            st.write(f"**{label}** — Confidence: `{conf:.2f}`")
                    else:
                        st.info("No confusion indicators detected in this image.")

            os.remove(temp_image_path)

    with tab_video:
        st.info("Upload an MP4 / AVI video. Max 500 frames.")
        MAX_OUTPUT_FRAMES = 500
        video_file = st.file_uploader("Upload a Video", type=["mp4", "avi", "mov"], key="vid_uploader")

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
                class_names    = list(conf_model.names.values())

                frame_idx = 0
                while True:
                    ret, frame = cap.read()
                    if not ret or frame_idx >= MAX_OUTPUT_FRAMES:
                        break

                    annotated, detections = predict_frame_conf(frame, conf_model)
                    writer.write(annotated)
                    all_detections.append(detections)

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

                st.subheader("📊 Session Analytics")
                show_metrics(frame_idx, all_detections, class_names)

                if timeline:
                    detected_classes = [c for c in class_names if any(t.get(c, 0) > 0 for t in timeline)]
                    if detected_classes:
                        st.plotly_chart(
                            build_timeline_chart(timeline, detected_classes),
                            use_container_width=True,
                        )

                with open(out_path, "rb") as f:
                    st.download_button(
                        label="⬇️ Download Annotated Video",
                        data=f,
                        file_name="confusion_annotated.mp4",
                        mime="video/mp4",
                    )

                os.remove(tmp_in_path)
                os.remove(out_path)

    with tab_webcam:
        st.info("Live inference.")
        col_ctrl1, col_ctrl2, _ = st.columns([1, 1, 4])
        start_btn = col_ctrl1.button("▶ Start", key="wc_start")
        stop_btn  = col_ctrl2.button("⏹ Stop",  key="wc_stop")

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
                st.error("Cannot access webcam.")
                st.session_state.webcam_running = False
            else:
                class_names = list(conf_model.names.values())
                FRAME_LIMIT = 1800
                try:
                    while st.session_state.webcam_running and frame_idx < FRAME_LIMIT:
                        ret, frame = cap.read()
                        if not ret: break

                        annotated, detections = predict_frame_conf(frame, conf_model)
                        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        feed_placeholder.image(annotated_rgb, channels="RGB", use_column_width=True)

                        if detections:
                            label_md = " &nbsp;|&nbsp; ".join(f"<b>{l}</b> <code>{c:.2f}</code>" for l, c in detections)
                            label_placeholder.markdown(f'<div style="color:#a78bfa;">{label_md}</div>', unsafe_allow_html=True)
                        else:
                            label_placeholder.markdown('<div style="color:#8b949e;">No detection</div>', unsafe_allow_html=True)

                        st.session_state.webcam_detections.append(detections)

                        tick = {"frame": frame_idx}
                        cnt  = defaultdict(int)
                        for label, _ in detections: cnt[label] += 1
                        for cls in class_names: tick[cls] = cnt.get(cls, 0)
                        st.session_state.webcam_timeline.append(tick)

                        frame_idx += 1
                        time.sleep(0.03)
                finally:
                    cap.release()

        if not st.session_state.webcam_running and st.session_state.webcam_detections:
            class_names = list(conf_model.names.values())
            st.subheader("📊 Session Analytics")
            show_metrics(
                len(st.session_state.webcam_timeline),
                st.session_state.webcam_detections,
                class_names,
            )
            detected_classes = [c for c in class_names if any(t.get(c, 0) > 0 for t in st.session_state.webcam_timeline)]
            if detected_classes:
                st.plotly_chart(
                    build_timeline_chart(st.session_state.webcam_timeline, detected_classes),
                    use_container_width=True,
                )

