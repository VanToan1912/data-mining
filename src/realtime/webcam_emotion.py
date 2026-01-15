import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ======================
# CONFIG
# ======================
EMOTION_MODEL_PATH = "models/emotion_vgg16.h5"

FACE_PROTO = "models/face_detector/deploy.prototxt"
FACE_MODEL = "models/face_detector/res10_300x300_ssd_iter_140000.caffemodel"

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.6

EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# ======================
# LOAD MODELS
# ======================
emotion_model = load_model(EMOTION_MODEL_PATH)
face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)

print("[INFO] Models loaded successfully")

# ======================
# PREPROCESS FACE
# ======================
def preprocess_face(face_img):
    face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    face_img = face_img.astype("float32") / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

# ======================
# START WEBCAM
# ======================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

print("[INFO] Webcam started. Press 'q' to quit.")

# ======================
# MAIN LOOP
# ======================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    (h, w) = frame.shape[:2]

    # ----------------------
    # DNN FACE DETECTION
    # ----------------------
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")

        # Ensure box is within frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        # ----------------------
        # EMOTION PREDICTION
        # ----------------------
        preds = emotion_model.predict(
            preprocess_face(face),
            verbose=0
        )

        idx = np.argmax(preds)
        emotion = EMOTIONS[idx]
        confidence_emotion = preds[0][idx]

        # ----------------------
        # DRAW RESULTS
        # ----------------------
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{emotion} ({confidence_emotion*100:.1f}%)",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition (DNN Face)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ======================
# CLEANUP
# ======================
cap.release()
cv2.destroyAllWindows()
print("[INFO] Webcam closed")
