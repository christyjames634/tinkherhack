import mediapipe as mp
import pyautogui
import time
import math
import cv2
import sys

# ================= CONFIG =================
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

EDGE_MARGIN = 0.15
SMOOTHING = 0.75

SCROLL_POWER = 1500
SCROLL_THRESHOLD = 2

PINCH_THRESHOLD = 0.04
LEFT_CLICK_THRESHOLD = 0.025

RIGHT_CLICK_COOLDOWN = 0.8
LEFT_CLICK_COOLDOWN = 0.4

# ================= INIT =================
mp_hands = mp.solutions.hands
SCREEN_W, SCREEN_H = pyautogui.size()

prev_x, prev_y = None, None
is_dragging = False
prev_scroll_pixel_y = None
last_right_click = 0
last_left_click = 0

# ================= HELPERS =================
def clamp(val, minv, maxv):
    return max(minv, min(val, maxv))

def remap(value, in_min, in_max, out_min, out_max):
    return (value - in_min) / (in_max - in_min) * (out_max - out_min) + out_min

def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def print_menu():
    print("\nAEROTOUCH CONTROLS")
    print("------------------")
    print("Move Hand        -> Move Cursor")
    print("Pinch            -> Select (Left Click)")
    print("Half Pinch       -> Right Click")
    print("Fist             -> Drag")
    print("Index + Middle   -> Scroll")
    print("Press Q          -> Exit\n")

# ================= MAIN =================
def main():
    global prev_x, prev_y, is_dragging, prev_scroll_pixel_y
    global last_right_click, last_left_click

    print_menu()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Webcam could not be opened. Exiting...")
        sys.exit(1)
    else:
        print("Webcam detected. Cursor control is active...")

    with mp_hands.Hands(max_num_hands=1,
                        min_detection_confidence=0.75,
                        min_tracking_confidence=0.75) as hands:

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("ERROR: Webcam disconnected.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                if res.multi_hand_landmarks:
                    hand = res.multi_hand_landmarks[0]
                    lm = hand.landmark

                    # CURSOR MOVEMENT
                    cam_x = clamp(lm[5].x, EDGE_MARGIN, 1 - EDGE_MARGIN)
                    cam_y = clamp(lm[5].y, EDGE_MARGIN, 1 - EDGE_MARGIN)
                    norm_x = remap(cam_x, EDGE_MARGIN, 1 - EDGE_MARGIN, 0, 1)
                    norm_y = remap(cam_y, EDGE_MARGIN, 1 - EDGE_MARGIN, 0, 1)
                    target_x = norm_x * SCREEN_W
                    target_y = norm_y * SCREEN_H

                    if prev_x is None:
                        prev_x, prev_y = target_x, target_y

                    smooth_x = prev_x * SMOOTHING + target_x * (1 - SMOOTHING)
                    smooth_y = prev_y * SMOOTHING + target_y * (1 - SMOOTHING)

                    pyautogui.moveTo(smooth_x, smooth_y)
                    prev_x, prev_y = smooth_x, smooth_y

                    # FINGER STATES
                    index_up = lm[8].y < lm[6].y
                    middle_up = lm[12].y < lm[10].y
                    ring_up = lm[16].y < lm[14].y
                    pinky_up = lm[20].y < lm[18].y

                    # DRAG (FIST)
                    if not index_up and not middle_up and not ring_up and not pinky_up:
                        if not is_dragging:
                            pyautogui.mouseDown()
                            is_dragging = True
                    else:
                        if is_dragging:
                            pyautogui.mouseUp()
                            is_dragging = False

                    # SCROLL (INDEX + MIDDLE)
                    if index_up and middle_up and not ring_up and not pinky_up:
                        fingertip_pixel_y = int(lm[8].y * frame.shape[0])
                        if prev_scroll_pixel_y is not None:
                            delta = prev_scroll_pixel_y - fingertip_pixel_y
                            if abs(delta) > SCROLL_THRESHOLD:
                                scroll_amount = int(delta * SCROLL_POWER / 100)
                                pyautogui.scroll(scroll_amount)
                        prev_scroll_pixel_y = fingertip_pixel_y
                    else:
                        prev_scroll_pixel_y = None

                    # CLICK GESTURES
                    pinch_dist = distance(lm[4], lm[8])

                    # LEFT CLICK → Pinch
                    if pinch_dist < PINCH_THRESHOLD:
                        if time.time() - last_left_click > LEFT_CLICK_COOLDOWN:
                            pyautogui.click()
                            last_left_click = time.time()

                    # RIGHT CLICK → Half Closed Index
                    elif lm[8].y > lm[6].y and lm[8].y < lm[5].y + 0.02:
                        if time.time() - last_right_click > RIGHT_CLICK_COOLDOWN:
                            pyautogui.rightClick()
                            last_right_click = time.time()

                # Check for exit
                if pyautogui.position() == (0,0):
                    # optional fail-safe
                    print("Exiting due to fail-safe (mouse moved to top-left).")
                    break

                # Exit when 'q' pressed in terminal
                if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                    if sys.stdin.read(1).lower() == 'q':
                        print("Exiting AeroTouch...")
                        break

        except KeyboardInterrupt:
            print("\nExiting AeroTouch...")

    cap.release()

if __name__ == "__main__":
    import select
    main()