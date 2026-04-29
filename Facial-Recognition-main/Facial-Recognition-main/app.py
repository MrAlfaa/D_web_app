import os
import av
import cv2
import json
import pickle
import time
import queue
import numpy as np
import streamlit as st
import face_recognition
import sounddevice as sd # Added
from scipy.io.wavfile import write # Added
from resemblyzer import VoiceEncoder, preprocess_wav # Added
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import pyttsx3
import threading

def speak(text):
    def run_speech():
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
    threading.Thread(target=run_speech, daemon=True).start()

# Constants
DB_PATH = "face_db.pkl"
RECORDS_DIR = "records"
VOICE_DB_DIR = "voices" # Added
os.makedirs(RECORDS_DIR, exist_ok=True)
os.makedirs(VOICE_DB_DIR, exist_ok=True) # Added

# Initialize Encoder once to save memory
@st.cache_resource
def get_voice_encoder():
    return VoiceEncoder()

encoder = get_voice_encoder()

# -----------------------
# Voice Functions
# -----------------------
def identify_voice(duration=5, fs=16000):
    """Captures audio and compares against stored .npy files."""
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write("temp_test.wav", fs, recording)
    
    try:
        wav = preprocess_wav("temp_test.wav")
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
        
        # Threshold for Resemblyzer is usually around 0.65 - 0.75
        if best_score > 0.70:
            return best_match, best_score
    except Exception as e:
        st.error(f"Voice Error: {e}")
    return None, 0

# -----------------------
# Database Functions
# -----------------------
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
    description = ""
    photos = []
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
            description = data.get("description", "")
            photos = data.get("photos", [])
    return description, photos

# -----------------------
# Recognition Processor
# -----------------------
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

# -----------------------
# Registration Processor
# -----------------------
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

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Memory Face & Voice ID", layout="wide")
st.title("🧠 Memory-Based Recognition (Face & Voice)")

if "identified_people" not in st.session_state:
    st.session_state.identified_people = set()

if "selected_person" not in st.session_state:
    st.session_state.selected_person = None

mode = st.sidebar.radio("Navigation", ["Identify Mode", "Register New Person"])

# -----------------------
# IDENTIFY MODE
# -----------------------
if mode == "Identify Mode":
    col1, col2 = st.columns([2, 1])

    with col1:
        ctx = webrtc_streamer(
            key="recognition",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=RecognitionProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        
        st.write("---")
        st.subheader("Voice Recognition")
        if st.button("🎤 Identify by Voice (Listen for 5s)"):
            with st.spinner("Listening..."):
                v_name, v_score = identify_voice()
                if v_name:
                    st.success(f"Voice detected: {v_name} (Conf: {v_score:.2f})")
                    if v_name not in st.session_state.identified_people:
                        st.session_state.identified_people.add(v_name)
                        desc, _ = load_person_record(v_name)
                        text_to_speak = f"Hello {v_name}."
                        if desc:
                            text_to_speak += f" {desc}"
                        speak(text_to_speak)
                else:
                    st.warning("Voice not recognized.")

    with col2:
        st.subheader("Detected Persons")
        list_container = st.container()
        
        if ctx.video_processor:
            try:
                while True:
                    name = ctx.video_processor.result_queue.get_nowait()
                    if name not in st.session_state.identified_people:
                        st.session_state.identified_people.add(name)
                        desc, _ = load_person_record(name)
                        text_to_speak = f"Hello {name}."
                        if desc:
                            text_to_speak += f" {desc}"
                        speak(text_to_speak)
            except queue.Empty:
                pass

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
            
    if ctx.state.playing:
        time.sleep(1)
        st.rerun()

# -----------------------
# REGISTER MODE
# -----------------------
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
                write("temp_reg.wav", fs, recording)
                
                wav = preprocess_wav("temp_reg.wav")
                embedding = encoder.embed_utterance(wav)
                np.save(f"voices/{name}.npy", embedding)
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