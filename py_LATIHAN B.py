import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)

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

            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Ambil jenis tangan (Right / Left)
            handedness = results.multi_handedness[idx].classification[0].label

            # Ambil landmark ibu jari & telunjuk
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            posisi = ""

            if handedness == "Right":
                if thumb_tip.x < index_tip.x:
                    posisi = "Telapak (Depan)"
                else:
                    posisi = "Punggung (Belakang)"

            elif handedness == "Left":
                if thumb_tip.x > index_tip.x:
                    posisi = "Telapak (Depan)"
                else:
                    posisi = "Punggung (Belakang)"

            cv2.putText(img, posisi, (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)

    cv2.imshow("Deteksi Depan Belakang", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()