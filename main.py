import cv2
import mediapipe as mp
import pygame
import time
import numpy as np

# ─── CONFIG ───────────────────────────────────────────────────────
ALARM_FILE = "alarm.mp3"       # Put your music file here
DOWN_THRESHOLD = 13            # ✅ CHANGED: Head pitch angle (degrees) to trigger
TRIGGER_SECONDS = 3            # How long before alarm fires
# ──────────────────────────────────────────────────────────────────

# Init MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ✅ NEW: Init MediaPipe Hands (to detect phone holding gesture)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ✅ NEW: Init MediaPipe Object Detection via drawing utils
mp_drawing = mp.solutions.drawing_utils

# Init pygame for audio
pygame.mixer.init()

# Start webcam
cap = cv2.VideoCapture(0)

looking_down_since = None
alarm_playing = False


def get_head_pitch(landmarks, img_h, img_w):
    """
    Calculate how far the head is tilted downward.
    Uses nose tip vs forehead landmark positions.
    """
    nose = landmarks[1]
    forehead = landmarks[10]
    chin = landmarks[152]

    nose_y = nose.y * img_h
    forehead_y = forehead.y * img_h
    chin_y = chin.y * img_h

    face_height = chin_y - forehead_y
    if face_height == 0:
        return 0
    nose_ratio = (nose_y - forehead_y) / face_height
    pitch = (nose_ratio - 0.5) * 60
    return pitch


def get_eye_gaze(landmarks):
    """
    Check if eyes are gazing downward.
    Compares iris position relative to eye corners.
    """
    left_iris_y = landmarks[468].y
    left_eye_top_y = landmarks[159].y
    left_eye_bot_y = landmarks[145].y

    eye_height = left_eye_bot_y - left_eye_top_y
    if eye_height == 0:
        return 0

    gaze_ratio = (left_iris_y - left_eye_top_y) / eye_height
    return gaze_ratio


def detect_phone(frame):
    """
    ✅ NEW: Detect rectangular object (phone) in lower portion of frame.
    Phones appear as dark rectangles held in hand, usually in bottom half.
    Uses edge detection + contour analysis to find phone-shaped objects.
    """
    img_h, img_w = frame.shape[:2]

    # Only look at bottom 60% of frame (where phone would be held)
    roi = frame[int(img_h * 0.4):, :]

    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Dilate edges to connect broken lines
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)

        # Phone should be a significant sized object
        if area < 3000:
            continue

        # Approximate contour to polygon
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        # Phone shape = 4 corners (rectangle)
        if len(approx) >= 4:
            x, y, w, h = cv2.boundingRect(approx)

            # Phone aspect ratio check: taller than wide (portrait mode)
            # or wider than tall (landscape) — but not square
            aspect_ratio = h / w if w > 0 else 0

            if 1.4 < aspect_ratio < 3.5 or 0.3 < aspect_ratio < 0.7:
                # Draw box around detected phone
                cv2.rectangle(frame,
                              (x, y + int(img_h * 0.4)),
                              (x + w, y + h + int(img_h * 0.4)),
                              (0, 0, 255), 2)
                cv2.putText(frame, "PHONE", (x, y + int(img_h * 0.4) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                return True

    return False


def play_alarm():
    global alarm_playing
    if not alarm_playing:
        try:
            pygame.mixer.music.load(ALARM_FILE)
            pygame.mixer.music.play(-1)  # Loop
            alarm_playing = True
            print("🔊 ALARM: Stop doomscrolling!")
        except Exception as e:
            print(f"Audio error: {e}")


def stop_alarm():
    global alarm_playing
    if alarm_playing:
        pygame.mixer.music.stop()
        alarm_playing = False
        print("✅ Good, you looked up!")


print("Starting Doomscroll Detector... Press Q to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)
    img_h, img_w = frame.shape[:2]

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_results = face_mesh.process(rgb)
    hand_results = hands.process(rgb)

    is_looking_down = False
    phone_detected = False  # ✅ NEW

    # ✅ NEW: Check for phone object in frame
    phone_detected = detect_phone(frame)

    # ✅ NEW: Check if hand is raised (holding phone gesture)
    hand_raised = False
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            # Wrist position - if wrist is in upper half, hand is raised (holding phone to face)
            wrist_y = hand_landmarks.landmark[0].y
            if wrist_y < 0.75:  # Upper 75% of frame
                hand_raised = True
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 200, 200), thickness=1)
            )

    if face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0].landmark

        pitch = get_head_pitch(landmarks, img_h, img_w)
        gaze = get_eye_gaze(landmarks)

        # ✅ CHANGED: Updated thresholds
        head_down = pitch > DOWN_THRESHOLD        # 13 degrees
        eyes_down = gaze > 0.60                   # ✅ CHANGED from 0.65

        is_looking_down = head_down or eyes_down

        # Display face debug info
        color = (0, 0, 255) if (is_looking_down or phone_detected) else (0, 255, 0)

        # ✅ NEW: Smarter status message
        if phone_detected and hand_raised:
            status = "PHONE IN HAND!"
        elif phone_detected:
            status = "PHONE DETECTED!"
        elif is_looking_down:
            status = "LOOKING DOWN!"
        else:
            status = "OK"

        cv2.putText(frame, f"Status: {status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Head pitch: {pitch:.1f}deg", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"Eye gaze: {gaze:.2f}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, f"Phone: {'YES' if phone_detected else 'NO'}", (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if phone_detected else (0, 255, 0), 2)

    # ✅ UPDATED: Alarm triggers on looking down OR phone detected
    should_alarm = is_looking_down or (phone_detected and hand_raised)

    # Timer logic
    if should_alarm:
        if looking_down_since is None:
            looking_down_since = time.time()
        elapsed = time.time() - looking_down_since
        remaining = max(0, TRIGGER_SECONDS - elapsed)
        cv2.putText(frame, f"Alarm in: {remaining:.1f}s", (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        if elapsed >= TRIGGER_SECONDS:
            play_alarm()
    else:
        looking_down_since = None
        stop_alarm()

    cv2.imshow("Doomscroll Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()




#to run the program just type "python main.py"