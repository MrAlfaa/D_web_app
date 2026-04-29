import sounddevice as sd
from scipy.io.wavfile import write
from resemblyzer import VoiceEncoder, preprocess_wav
import numpy as np
import os

fs = 16000
seconds = 5

print("Listening...")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
sd.wait()

write("test.wav", fs, recording)

encoder = VoiceEncoder()

wav = preprocess_wav("test.wav")
test_embedding = encoder.embed_utterance(wav)

best_match = None
best_score = -1

for file in os.listdir("voices"):
    person = file.replace(".npy","")
    embedding = np.load(f"voices/{file}")

    score = np.dot(test_embedding, embedding)

    if score > best_score:
        best_score = score
        best_match = person

print("Detected person:", best_match)
print("Confidence:", best_score)