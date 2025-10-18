import cv2
import numpy as np
import time
import winsound   # for alarm sound on Windows

# ========== PARAMETERS ==========
EAR_THRESH = 0.25        # Eye Aspect Ratio threshold
EAR_CONSEC_FRAMES = 15   # Frames to count as drowsy
YAWN_THRESH = 30         # Lip distance threshold
YAWN_DURATION = 2        # Seconds mouth must stay open

# Load face detector and landmarks model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
facemark = cv2.face.createFacemarkLBF()
facemark.loadModel("lbfmodel.yaml")  # download and place in folder

# ========== FUNCTIONS ==========
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def lip_distance(shape):
    top_lip = np.mean(shape[50:53, 1]) + np.mean(shape[61:64, 1])
    bottom_lip = np.mean(shape[65:68, 1]) + np.mean(shape[56:59, 1])
    return abs(top_lip/2 - bottom_lip/2)

# ========== MAIN LOOP ==========
cap = cv2.VideoCapture(0)

blink_counter = 0
eye_closed_start = None
yawn_start_time = None
yawn_alert = False
yawn_max = 0

print("Starting video stream... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        _, landmarks = facemark.fit(gray, np.array([(x, y, w, h)]))

        for lm in landmarks:
            shape = lm[0]

            # Eyes
            leftEye = shape[36:42]
            rightEye = shape[42:48]
            ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0

            # Mouth
            lip_dist = lip_distance(shape)

            # Draw contours
            cv2.polylines(frame, [np.int32(leftEye)], True, (0,255,0), 1)
            cv2.polylines(frame, [np.int32(rightEye)], True, (0,255,0), 1)
            cv2.polylines(frame, [np.int32(shape[48:60])], True, (0,255,0), 1)

            # ===== Drowsiness detection (eyes) =====
            if ear < EAR_THRESH:
                if eye_closed_start is None:
                    eye_closed_start = time.time()
                blink_counter += 1

                if blink_counter >= EAR_CONSEC_FRAMES:
                    duration = time.time() - eye_closed_start
                    cv2.putText(frame, "DROWSINESS ALERT!", (10,60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                    # Alarm intensity increases with duration
                    freq = int(1000 + duration * 300)   # Hz
                    dur = int(500 + duration * 100)     # ms
                    winsound.Beep(min(freq, 4000), min(dur, 2000))

            else:
                blink_counter = 0
                eye_closed_start = None

            # ===== Yawn detection (ignores talking) =====
            if lip_dist > YAWN_THRESH:
                if yawn_start_time is None:
                    yawn_start_time = time.time()
                    yawn_max = lip_dist
                else:
                    yawn_max = max(yawn_max, lip_dist)
                    if time.time() - yawn_start_time >= YAWN_DURATION and yawn_max > YAWN_THRESH * 1.3:
                        yawn_alert = True
            else:
                yawn_start_time = None
                yawn_alert = False

            if yawn_alert:
                cv2.putText(frame, "YAWN ALERT!", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                winsound.Beep(2000, 800)  # single beep for yawn

            # Show values
            cv2.putText(frame, f"EAR: {ear:.2f}", (300,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
            cv2.putText(frame, f"YAWN: {lip_dist:.2f}", (300,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()