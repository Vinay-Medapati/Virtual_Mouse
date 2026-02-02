from flask import Flask, render_template, request, redirect, url_for
from threading import Thread
import cv2
import mediapipe as mp
import pyautogui
import math

app = Flask(__name__)
is_running = False

def run_virtual_mouse():
    global is_running
    cap = cv2.VideoCapture(0)
    hand_detector = mp.solutions.hands.Hands(max_num_hands=1)
    drawing_utils = mp.solutions.drawing_utils
    screen_width, screen_height = pyautogui.size()

    def get_finger_status(landmarks):
        tips_ids = [4, 8, 12, 16, 20]
        return [landmarks[tip].y < landmarks[tip - 2].y for tip in tips_ids]

    def distance(p1, p2):
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    while is_running:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output = hand_detector.process(rgb_frame)
        hands = output.multi_hand_landmarks
        frame_height, frame_width, _ = frame.shape

        if hands:
            for hand in hands:
                drawing_utils.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                landmarks = hand.landmark
                finger_status = get_finger_status(landmarks)

                index_finger = landmarks[8]
                x = int(index_finger.x * frame_width)
                y = int(index_finger.y * frame_height)
                screen_x = screen_width / frame_width * x
                screen_y = screen_height / frame_height * y
                pyautogui.moveTo(screen_x, screen_y)

                if distance(landmarks[8], landmarks[4]) < 0.03:
                    pyautogui.click()
                    pyautogui.sleep(0.5)

                if distance(landmarks[12], landmarks[4]) < 0.03:
                    pyautogui.rightClick()
                    pyautogui.sleep(0.5)

                if finger_status[1] and finger_status[2] and not any(finger_status[3:]):
                    pyautogui.scroll(30)
                    pyautogui.sleep(0.3)

                if finger_status[1] and finger_status[4] and not finger_status[2] and not finger_status[3]:
                    pyautogui.scroll(-30)
                    pyautogui.sleep(0.3)

        cv2.imshow("Virtual Mouse", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start', methods=['POST'])
def start():
    global is_running
    if not is_running:
        is_running = True
        Thread(target=run_virtual_mouse).start()
    return redirect(url_for('index'))

@app.route('/stop', methods=['POST'])
def stop():
    global is_running
    is_running = False
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
