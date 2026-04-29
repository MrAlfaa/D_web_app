import cv2
import face_recognition

def start_face_recognition():

    video = cv2.VideoCapture(0)

    while True:
        ret, frame = video.read()

        # face detection
        face_locations = face_recognition.face_locations(frame)

        for face in face_locations:
            print("Face detected")

        cv2.imshow("Camera", frame)

        if cv2.waitKey(1) == 27:
            break

    video.release()