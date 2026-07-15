import cv2
import mediapipe as mp
import csv
import time

mp_hands = mp.solutions.hands

labels = [
    "HELLO", "YES", "NO", "THANKYOU",
    "PLEASE", "SORRY", "ILOVEYOU",
    "GOOD", "BAD", "HELP"
]

cap = cv2.VideoCapture(0)

cv2.namedWindow("ASL Data Collection", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(
    "ASL Data Collection",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

FONT = cv2.FONT_HERSHEY_PLAIN
GREEN = (0, 200, 120)
RED = (0, 0, 255)

with open("asl_data.csv", "w", newline="") as f:
    writer = csv.writer(f)

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        for label in labels:

            # ---------- GET READY TIMER ----------
            start = time.time()
            while time.time() - start < 5:
                ret, frame = cap.read()
                if not ret:
                    continue

                h, w, _ = frame.shape
                remaining = 5 - int(time.time() - start)

                text = f"Get Ready : {label} ({remaining})"
                font_scale = 2.2
                thickness = 2

                (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, thickness)

                if tw > w - 40:
                    font_scale = 1.8
                    (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, thickness)

                x = (w - tw) // 2
                y = th + 40

                cv2.putText(frame, text, (x, y),
                            FONT, font_scale, GREEN, thickness, cv2.LINE_AA)

                cv2.imshow("ASL Data Collection", frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                    break

            # ---------- DATA COLLECTION ----------
            count = 0
            while count < 200:
                ret, frame = cap.read()
                if not ret:
                    continue

                h, w, _ = frame.shape

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                hand_detected = False

                if result.multi_hand_landmarks:
                    hand_detected = True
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

                    writer.writerow([label] + landmarks)
                    count += 1

                # ---------- TOP TEXT ----------
                top_text = f"{label}   {count}/200"
                font_scale = 2.0
                thickness = 2

                (tw, th), _ = cv2.getTextSize(top_text, FONT, font_scale, thickness)

                if tw > w - 40:
                    font_scale = 1.6
                    (tw, th), _ = cv2.getTextSize(top_text, FONT, font_scale, thickness)

                x = (w - tw) // 2
                y = th + 40

                cv2.putText(frame, top_text, (x, y),
                            FONT, font_scale, GREEN, thickness, cv2.LINE_AA)

                # ---------- STATUS TEXT ----------
                status_text = "HAND DETECTED" if hand_detected else "SHOW YOUR HAND"
                status_scale = 1.4
                status_thick = 2

                (stw, sth), _ = cv2.getTextSize(
                    status_text, FONT, status_scale, status_thick
                )

                sx = (w - stw) // 2
                sy = h - 40

                cv2.putText(frame, status_text, (sx, sy),
                            FONT, status_scale, RED, status_thick, cv2.LINE_AA)

                cv2.imshow("ASL Data Collection", frame)

                if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                    break

cap.release()
cv2.destroyAllWindows()

print("✅ Data collection completed")