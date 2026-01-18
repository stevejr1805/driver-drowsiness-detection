import os
# Fix for Protobuf version conflicts
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import cv2
import numpy as np
import time
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
import threading
import winsound

# ==========================================
# 1. PARAMETERS & THRESHOLDS
# ==========================================
MODEL_PATH = "models/eye_state_cnn.keras"
IMG_SIZE = 64
EAR_THRESHOLD = 0.21   # Threshold for eye closure
DROWSY_TIME = 2.0      # Seconds of closure to trigger alarm
BLINK_COOLDOWN = 0.15  # Buffer time to avoid double counting a blink

# ==========================================
# 2. INITIALIZATION
# ==========================================
try:
    model = load_model(MODEL_PATH, compile=False)
    print("✅ CNN model loaded successfully")
except Exception as e:
    print(f"❌ Model Load Error: {e}")
    exit()

cap = cv2.VideoCapture(0)
time.sleep(2) # Camera warm-up

mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
face_mesh = mp_face.FaceMesh(refine_landmarks=True, min_detection_confidence=0.6)

# Eye Landmark Indices (MediaPipe)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ==========================================
# 3. CORE FUNCTIONS
# ==========================================
alarm_running = False

def play_alarm():
    global alarm_running
    while alarm_running:
        # This uses the Windows "Critical Stop" or "Exclamation" sound
        # It is much louder and guaranteed to use your speakers
        winsound.MessageBeep(winsound.MB_ICONHAND) 
        time.sleep(0.8)

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def predict_eye_state(eye_img):
    try:
        img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
        img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 1))
        tensor_img = tf.convert_to_tensor(img, dtype=tf.float32)
        preds = model(tensor_img, training=False)
        raw_pred = preds.numpy()[0][0]
        # Adjust logic threshold based on your training labels
        return "Closed" if raw_pred > 0.5 else "Open", raw_pred
    except:
        return "Unknown", 0.0

# ==========================================
# 4. MONITORING VARIABLES
# ==========================================
eye_closed_start_time = None
status = "ALERT"
blink_count = 0
is_blinking = False
start_time = time.time()

print("🚀 Drowsiness Detection System Active. Press 'ESC' to exit.")

# ==========================================
# 5. MAIN DETECTION LOOP
# ==========================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    eye_state = "Unknown"
    ear = 0.0

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Calculate EAR for both eyes
            l_pts = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE])
            r_pts = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE])
            ear = (eye_aspect_ratio(l_pts) + eye_aspect_ratio(r_pts)) / 2.0

            # --- BLINK DETECTION LOGIC ---
            if ear < EAR_THRESHOLD:
                if not is_blinking:
                    is_blinking = True
                    blink_count += 1
            elif ear > EAR_THRESHOLD + 0.02:
                is_blinking = False

            # --- DROWSINESS LOGIC ---
            if ear < EAR_THRESHOLD:
                eye_state = "Closed"
                if eye_closed_start_time is None:
                    eye_closed_start_time = time.time()
                
                duration = time.time() - eye_closed_start_time
                if duration >= DROWSY_TIME:
                    status = "DROWSY"
                    # Only start the thread if it's not already running
                    if not alarm_running:
                        print("🚨 ALARM TRIGGERED!")
                        alarm_running = True
                        t = threading.Thread(target=play_alarm, daemon=True)
                        t.start()
            else:
                eye_state = "Open"
                status = "ALERT"
                eye_closed_start_time = None
                if alarm_running:
                    print("✅ Alarm Stopped")
                    alarm_running = False # This will kill the while loop in the thread

            # Visual Feedback (Landmarks)
            mp_drawing.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_CONTOURS,
                None, mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1))

    # --- UI CALCULATIONS ---
    elapsed_time = (time.time() - start_time) / 60 # per minute
    bpm = blink_count / elapsed_time if elapsed_time > 0 else 0

    # --- UI OVERLAY ---
    overlay_clr = (0, 0, 255) if status == "DROWSY" else (0, 255, 0)
    cv2.rectangle(frame, (0, 0), (280, 180), (30, 30, 30), -1) # Background box
    
    cv2.putText(frame, f"STATUS: {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, overlay_clr, 2)
    cv2.putText(frame, f"EAR: {ear:.2f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(frame, f"Blinks: {blink_count}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(frame, f"BPM: {bpm:.1f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)

    cv2.imshow("Driver Drowsiness Analysis", frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()