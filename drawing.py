import cv2
import mediapipe as mp
import numpy as np

# Initialize camera
cap = cv2.VideoCapture(0)

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

canvas = None
prev_point = None
color = (0, 255, 0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    index_finger_tip = None
    draw_mode = False
    eraser_mode = False   # ✅ FIX

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape

            # Landmarks
            index_tip = handLms.landmark[8]
            index_pip = handLms.landmark[6]

            middle_tip = handLms.landmark[12]
            middle_pip = handLms.landmark[10]

            ring_tip = handLms.landmark[16]
            ring_pip = handLms.landmark[14]

            pinky_tip = handLms.landmark[20]
            pinky_pip = handLms.landmark[18]

            # Finger states
            index_up = index_tip.y < index_pip.y
            middle_up = middle_tip.y < middle_pip.y
            ring_up = ring_tip.y < ring_pip.y
            pinky_up = pinky_tip.y < pinky_pip.y

            # 🎨 DRAW MODE (only index up)
            if index_up and not middle_up:
                draw_mode = True
                index_finger_tip = (int(index_tip.x * w), int(index_tip.y * h))

            # 🧽 ERASER MODE (Palm Open)
            elif index_up and middle_up and ring_up and pinky_up:
                eraser_mode = True
                # Palm center using wrist
                wrist = handLms.landmark[0]
                palm_center = (int(wrist.x * w), int(wrist.y * h))

                # Dynamic palm width
                palm_width = int(abs(index_tip.x - pinky_tip.x) * w)
                erase_radius = max(40, palm_width)  # minimum size safety

    # ✏ Drawing logic
    if draw_mode and index_finger_tip:
        if prev_point:
            cv2.line(canvas, prev_point, index_finger_tip, color, 5)
        prev_point = index_finger_tip

    # 🧽 Eraser logic
    elif eraser_mode:
        cv2.circle(canvas, palm_center, erase_radius, (0, 0, 0), -1)
        prev_point = None

    else:
        prev_point = None

    # Merge frame + canvas
    output = cv2.addWeighted(frame, 0.7, canvas, 0.3, 0)

    # Show mode text
    if eraser_mode:
        cv2.putText(output, "ERASER MODE", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(output,
                "R:Red G:Green B:Blue C:Clear S:Save ESC:Exit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2)

    cv2.imshow("AI AIR CANVAS", output)

    key = cv2.waitKey(1)

    # Color controls
    if key == ord('r'):
        color = (0, 0, 255)
    if key == ord('g'):
        color = (0, 255, 0)
    if key == ord('b'):
        color = (255, 0, 0)

    # Clear
    if key == ord('c'):
        canvas = np.zeros_like(frame)

    # Save
    if key == ord('s'):
        cv2.imwrite("my_drawing.png", canvas)
        print("Drawing Saved!")

    # Exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()