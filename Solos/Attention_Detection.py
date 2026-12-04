import cv2
import mediapipe as mp
import numpy as np
import time

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize MediaPipe drawing utilities
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# Eye landmarks indices (for EAR calculation)
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [386, 385, 387, 398, 373, 380]

# Eye-based constants
EYE_AR_THRESH = 0.52
EYE_AR_CONSEC_FRAMES = 20

# Head-pose-based constants
HEAD_POSE_YAW_THRESH = 35.0

# Counters
COUNTER = 0
last_detection_time = time.time()

def euclidean_distance(point1, point2):
    return np.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2)

def get_ear(eye_landmarks, landmarks):
    try:
        A = euclidean_distance(landmarks[eye_landmarks[1]], landmarks[eye_landmarks[5]])
        B = euclidean_distance(landmarks[eye_landmarks[2]], landmarks[eye_landmarks[4]])
        C = euclidean_distance(landmarks[eye_landmarks[0]], landmarks[eye_landmarks[3]])
        ear = (A + B) / (2.0 * C)
        return ear
    except IndexError:
        return 0.0

def get_head_pose(landmarks, frame_w, frame_h):
    try:
        image_points = np.array([
            (landmarks[1].x * frame_w, landmarks[1].y * frame_h),    # Nose tip
            (landmarks[199].x * frame_w, landmarks[199].y * frame_h), # Chin
            (landmarks[33].x * frame_w, landmarks[33].y * frame_h),  # Left eye left corner
            (landmarks[263].x * frame_w, landmarks[263].y * frame_h), # Right eye right corner
            (landmarks[61].x * frame_w, landmarks[61].y * frame_h),  # Left mouth corner
            (landmarks[291].x * frame_w, landmarks[291].y * frame_h)  # Right mouth corner
        ], dtype="double")

        model_points = np.array([
            (0.0, 0.0, 0.0),        # Nose tip
            (0.0, -330.0, -65.0),   # Chin
            (-225.0, 170.0, -135.0), # Left eye left corner
            (225.0, 170.0, -135.0), # Right eye right corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0)  # Right mouth corner
        ])

        focal_length = frame_w
        center = (frame_w / 2, frame_h / 2)
        camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]], dtype="double")
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

        if success:
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            pitch, yaw, roll = cv2.RQDecomp3x3(rotation_matrix)[0]
            return yaw, pitch, roll
    except (IndexError, cv2.error):
        return None, None, None

    return None, None, None

def check_head_pose(yaw, pitch):
    if yaw is None or pitch is None:
        return False  # Treat as not attentive
    if abs(yaw) > HEAD_POSE_YAW_THRESH:
        return False
    return True

# Start video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Starting combined attention detection. Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_h, frame_w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)
    ATTENTION_STATUS = "Attentive"
    face_landmarks_detected = False

    if results.multi_face_landmarks:
        face_landmarks_detected = True
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # --- Eye-based attention ---
            left_ear = get_ear(LEFT_EYE_INDICES, landmarks)
            right_ear = get_ear(RIGHT_EYE_INDICES, landmarks)
            ear = (left_ear + right_ear) / 2.0

            if ear < EYE_AR_THRESH:
                COUNTER += 1
            else:
                COUNTER = 0

            eye_attentive = COUNTER < EYE_AR_CONSEC_FRAMES

            # --- Head-pose-based attention ---
            yaw, pitch, roll = get_head_pose(landmarks, frame_w, frame_h)
            head_pose_attentive = check_head_pose(yaw, pitch)

            # --- Combine both: if either shows inattention, mark as not attentive ---
            if not eye_attentive or not head_pose_attentive:
                ATTENTION_STATUS = "Not Attentive"
            else:
                ATTENTION_STATUS = "Attentive"

            # Draw face mesh
            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=drawing_spec
            )

    else:
        # No face detected → mark as Not Attentive after 2s
        if (time.time() - last_detection_time) > 2.0:
            ATTENTION_STATUS = "Not Attentive"
            COUNTER = 0

    if face_landmarks_detected:
        last_detection_time = time.time()

    # Display status
    cv2.putText(frame, f"Status: {ATTENTION_STATUS}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow('Attention Detection', frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
