import os
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
from resemblyzer import preprocess_wav
import streamlit as st
from utils.encoder import encoder
from config import VOICE_DB_DIR

def identify_voice(duration=5, fs=16000):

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

        if best_score > 0.70:
            return best_match, best_score

    except Exception as e:
        st.error(f"Voice Error: {e}")

    return None, 0