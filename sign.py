import cv2
import mediapipe as mp
import pandas as pd
import os

# Initialize Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# CSV setup 
csv_file = "/Users/shrenidhic/Downloads/sign_language_detector/sign_dataset.csv"
if not os.path.exists(csv_file):
    columns = [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)] + ["label"]
    df = pd.DataFrame(columns=columns)
    df.to_csv(csv_file, index=False)

# Start video capture
cap = cv2.VideoCapture(0)

label = input("Enter the sign label (e.g., Hello, Yes, No): ")
print("Press 's' to save a frame with this label. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            # Show label on screen
            cv2.putText(frame, f"Label: {label}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Wait for key
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                df = pd.read_csv(csv_file)
                df.loc[len(df)] = landmarks + [label]
                df.to_csv(csv_file, index=False)
                print(f"Saved sign '{label}'")
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

    cv2.imshow("Sign Collector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
