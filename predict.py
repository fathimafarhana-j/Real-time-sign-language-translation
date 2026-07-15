import cv2
import mediapipe as mp
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from collections import deque

# ---------- LOAD MODEL & FILES ----------
model = load_model("asl_model.h5")
labels = np.load("labels.npy", allow_pickle=True)
scaler = joblib.load("scaler.save")   # IMPORTANT

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

cv2.namedWindow("ASL Translator", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(
    "ASL Translator",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

history = deque(maxlen=15)

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        word = "No Hand"
        confidence = 0.0

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            landmarks = []
            base_x = hand.landmark[0].x
            base_y = hand.landmark[0].y
            base_z = hand.landmark[0].z

            for lm in hand.landmark:
                landmarks.extend([
                    lm.x - base_x,
                    lm.y - base_y,
                    lm.z - base_z
                ])

            # ---------- PREPROCESS ----------
            landmarks = np.array(landmarks).reshape(1, 63)
            landmarks = scaler.transform(landmarks)   # IMPORTANT

            # ---------- PREDICTION ----------
            pred = model.predict(landmarks, verbose=0)[0]

            history.append(pred)
            avg_pred = np.mean(history, axis=0)

            index = np.argmax(avg_pred)
            confidence = avg_pred[index]

            if confidence > 0.45:
                word = labels[index]
            else:
                word = "Unknown"

            # ---------- DRAW HAND ----------
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        # ---------- DISPLAY TEXT ----------
        text = f"{word} ({confidence:.2f})"

        font_scale = 2
        thickness = 4

        (tw, th), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness
        )

        x = (w - tw) // 2
        y = 100

        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 255, 0),
            thickness,
            cv2.LINE_AA
        )

        cv2.imshow("ASL Translator", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()