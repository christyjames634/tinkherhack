
import cv2                    # OpenCV for webcam capture and display
import mediapipe as mp        # MediaPipe for hand tracking
import pyautogui              # Control mouse actions
import time                   # For cooldown timing
import math                   # For distance calculation

# ================= CONFIG =================
pyautogui.FAILSAFE = True     # Move mouse to top-left to instantly stop program
pyautogui.PAUSE = 0           # No delay between PyAutoGUI actions

EDGE_MARGIN = 0.15            # Ignore edges of camera frame (reduces jitter)
SMOOTHING = 0.75              # Cursor smoothing factor (higher = smoother, slower)

SCROLL_POWER = 1500           # Multiplier for scroll strength
SCROLL_THRESHOLD = 2          # Minimum pixel movement to trigger scroll

PINCH_THRESHOLD = 0.04        # Distance threshold for pinch detection
RIGHT_CLICK_COOLDOWN = 0.8    # Time delay between right clicks

LEFT_CLICK_THRESHOLD = 0.025
LEFT_CLICK_COOLDOWN = 0.4
# =========================================

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Get screen resolution
SCREEN_W, SCREEN_H = pyautogui.size()

# Variables to store previous states
prev_x, prev_y = None, None           # For smoothing cursor movement
is_dragging = False                   # Track drag state
prev_scroll_pixel_y = None            # Track previous scroll position
last_right_click = 0     
last_left_click = 0             # Track last right click time


# =============== HELPERS ==================

def clamp(val, minv, maxv):
    """
    Restrict value within a minimum and maximum range.
    Prevents cursor from jumping outside safe margin.
    """
    return max(minv, min(val, maxv))


def remap(value, in_min, in_max, out_min, out_max):
    """
    Convert value from one range to another.
    Example:
    Camera coordinate (0.15–0.85)
    → Screen coordinate (0–1920 pixels)
    """
    return (value - in_min) / (in_max - in_min) * (out_max - out_min) + out_min


def distance(p1, p2):
    """
    Calculate Euclidean distance between two landmarks.
    Used for pinch detection.
    """
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


# =============== MAIN =====================

def draw_menu(frame):
   
    overlay = frame.copy()
    h, w, _ = frame.shape

    # Background rectangle (top-left panel)
    cv2.rectangle(overlay, (10, 10), (450, 220), (0, 0, 0), -1)

    # Add transparency
    alpha = 0.6
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Title
    cv2.putText(frame, "AEROTOUCH CONTROLS",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2)

    controls = [
         
    "Move Hand        -> Move Cursor",
    "Pinch      -> Select (Left Click)",
    "Half Pinch         -> Right Click",
    "Fist             -> Drag",
    "Index + Middle   -> Scroll",
    "Press Q          -> Exit"
]
    

    y = 70
    for line in controls:
        cv2.putText(frame, line,
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1)
        y += 30

    return frame


def main():
    global prev_x, prev_y
    global is_dragging, prev_scroll_pixel_y
    global last_right_click
    global last_left_click

    # Start webcam
    cap = cv2.VideoCapture(0)

    # Initialize MediaPipe Hand tracking
    with mp_hands.Hands(
        max_num_hands=1,                  # Detect only one hand
        min_detection_confidence=0.75,    # Minimum detection confidence
        min_tracking_confidence=0.75      # Minimum tracking confidence
    ) as hands:

        # Loop while webcam is open
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame horizontally for natural mirror effect
            frame = cv2.flip(frame, 1)

            # Convert BGR (OpenCV format) to RGB (MediaPipe requirement)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process frame to detect hands
            res = hands.process(rgb)

            # If at least one hand is detected
            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]  # Take first detected hand
                lm = hand.landmark                  # List of 21 landmarks

                # ================= CURSOR MOVEMENT =================

                # Use index finger MCP joint as reference
                cam_x = clamp(lm[5].x, EDGE_MARGIN, 1 - EDGE_MARGIN)
                cam_y = clamp(lm[5].y, EDGE_MARGIN, 1 - EDGE_MARGIN)

                # Normalize camera values (0–1 range)
                norm_x = remap(cam_x, EDGE_MARGIN, 1 - EDGE_MARGIN, 0, 1)
                norm_y = remap(cam_y, EDGE_MARGIN, 1 - EDGE_MARGIN, 0, 1)

                # Convert to actual screen pixels
                target_x = norm_x * SCREEN_W
                target_y = norm_y * SCREEN_H

                # Initialize smoothing on first frame
                if prev_x is None:
                    prev_x, prev_y = target_x, target_y

                # Apply exponential smoothing
                smooth_x = prev_x * SMOOTHING + target_x * (1 - SMOOTHING)
                smooth_y = prev_y * SMOOTHING + target_y * (1 - SMOOTHING)

                # Move mouse
                pyautogui.moveTo(smooth_x, smooth_y)

                # Update previous position
                prev_x, prev_y = smooth_x, smooth_y

                # ================= FINGER STATE DETECTION =================

                # Check if each finger is raised
                index_up  = lm[8].y < lm[6].y
                middle_up = lm[12].y < lm[10].y
                ring_up   = lm[16].y < lm[14].y
                pinky_up  = lm[20].y < lm[18].y

                # ================= DRAG MODE (FIST) =================

                # If all fingers folded → activate drag
                if not index_up and not middle_up and not ring_up and not pinky_up:
                    if not is_dragging:
                        pyautogui.mouseDown()  # Hold mouse button
                        is_dragging = True
                        cv2.putText(frame, "DRAG MODE",
                                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 0, 255), 2)
                else:
                    # Release drag when fingers open
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False

                # ================= SCROLL MODE =================

                # If index + middle up → scroll gesture
                if index_up and middle_up and not ring_up and not pinky_up:

                    # Convert fingertip Y position into pixel value
                    fingertip_pixel_y = int(lm[8].y * frame.shape[0])

                    if prev_scroll_pixel_y is not None:
                        delta = prev_scroll_pixel_y - fingertip_pixel_y

                        # Trigger scroll only if movement is large enough
                        if abs(delta) > SCROLL_THRESHOLD:
                            scroll_amount = int(delta * SCROLL_POWER / 100)
                            pyautogui.scroll(scroll_amount)

                            cv2.putText(frame, "SCROLL MODE",
                                        (20, 100), cv2.FONT_HERSHEY_SIMPLEX,
                                        1, (255, 0, 0), 2)

                    # Store current Y for next frame comparison
                    prev_scroll_pixel_y = fingertip_pixel_y
                else:
                    prev_scroll_pixel_y = None

                # ================= RIGHT CLICK (PINCH) =================

                # Calculate distance between thumb tip (4) and index tip (8)
                   # ================= CLICK SYSTEM (PINCH) =================
                # ================= CLICK SYSTEM =================
                # ================= CLICK SYSTEM =================

                pinch_dist = distance(lm[4], lm[8])

                # ✅ LEFT CLICK → Pinch
                if pinch_dist < PINCH_THRESHOLD:
                    if time.time() - last_left_click > LEFT_CLICK_COOLDOWN:
                        pyautogui.click()
                        last_left_click = time.time()
                        cv2.putText(frame, "LEFT CLICK",
                            (20, 150), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 255, 0), 2)

             # ✅ RIGHT CLICK → Index Half Closed
                # Condition: index tip is between its base and middle joint
                elif lm[8].y > lm[6].y and lm[8].y < lm[5].y + 0.02:
                    if time.time() - last_right_click > RIGHT_CLICK_COOLDOWN:
                        pyautogui.rightClick()
                        last_right_click = time.time()
                        cv2.putText(frame, "RIGHT CLICK",
                         (20, 180), cv2.FONT_HERSHEY_SIMPLEX,
                          1, (0, 255, 0), 2)

               

            else:
                # Reset tracking if no hand detected
                prev_x, prev_y = None, None
                prev_scroll_pixel_y = None

            frame = draw_menu(frame)
            # Display window
            cv2.imshow("AeroTouch - Advanced Mode", frame)

            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Release webcam and close windows
    cap.release()
    cv2.destroyAllWindows()


# Run main function
if __name__ == "__main__":
    main()
