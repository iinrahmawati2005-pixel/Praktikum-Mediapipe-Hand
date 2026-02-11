import cv2
import mediapipe as mp

# Inisialisasi kamera
cap = cv2.VideoCapture(0)

# Inisialisasi mediapipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands()

while True:
    success, img = cap.read()
    if not success:
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            # Gambar landmark tangan
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Cek klasifikasi kanan/kiri
            handedness = results.multi_handedness[idx].classification[0].label

            if handedness == "Right":
                cv2.putText(img, "kanan", (200, 50),
                            cv2.FONT_HERSHEY_PLAIN, 3,
                            (255, 0, 0), 3)
            elif handedness == "Left":
                cv2.putText(img, "kiri", (200, 50),
                            cv2.FONT_HERSHEY_PLAIN, 3,
                            (0, 0, 255), 3)

    cv2.imshow("Webcam", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()