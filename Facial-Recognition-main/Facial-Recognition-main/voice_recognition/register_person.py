import sounddevice as sd
from scipy.io.wavfile import write
from resemblyzer import VoiceEncoder, preprocess_wav
import numpy as np
import os

fs = 16000
seconds = 5

name = input("Enter person's name: ")

print("Speak now...")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
sd.wait()

write("temp.wav", fs, recording)

encoder = VoiceEncoder()

wav = preprocess_wav("temp.wav")
embedding = encoder.embed_utterance(wav)

os.makedirs("voices", exist_ok=True)
np.save(f"voices/{name}.npy", embedding)

print(f"{name} registered successfully!")