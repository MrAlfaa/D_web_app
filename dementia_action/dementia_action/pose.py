import cv2
import numpy as np
import os
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# ==== CONFIG ====
MODEL_PATH = "action_lstm_model.keras"
SEQUENCE_LENGTH = 30
THRESHOLD = 0.6
# =================

# Load models
pose_model = YOLO("yolov8n-pose.pt")
lstm_model = load_model(MODEL_PATH)

# Labels must match training order
labels = [
    "Fall Down",
    "Lying Down",
    "Sit down",
    "Sitting",
    "Stand up",
    "Standing",
    "Walking"
]

sequence = []

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    results = pose_model(frame, verbose=False)

    if results[0].keypoints is not None:
        kpts = results[0].keypoints.xy

        if len(kpts) > 0:
            kpts = kpts[0].cpu().numpy()

            # Normalize
            kpts[:, 0] /= 640
            kpts[:, 1] /= 480

            sequence.append(kpts.flatten())
            sequence = sequence[-SEQUENCE_LENGTH:]

            if len(sequence) == SEQUENCE_LENGTH:
                input_data = np.expand_dims(sequence, axis=0)
                res = lstm_model.predict(input_data, verbose=0)[0]

                if np.max(res) > THRESHOLD:
                    action = labels[np.argmax(res)]
                    confidence = np.max(res)

                    cv2.putText(
                        frame,
                        f"{action} ({confidence:.2f})",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

    # Draw pose
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Pose + Action Recognition", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()