from cvzone.FaceDetectionModule import FaceDetector
import cv2
from vpython import box, vector, scene, rate, color
import random

# Setup VPython scene
scene.title = "3D Head Tracking - Multiple Faces"
scene.width = 640
scene.height = 480
scene.background = vector(0.2, 0.2, 0.2)

# Setup webcam and face detector
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)
detector = FaceDetector(minDetectionCon=0.8)  # allow up to 5 faces

# Sensitivity multipliers
x_sensitivity = 0.05
y_sensitivity = 0.05
z_sensitivity = 0.05

# For smoothing movement
history_length = 5
faces_data = {}  # store data for each face (cube, history, color)

def random_color():
    return vector(random.random(), random.random(), random.random())

while True:
    rate(60)
    success, img = cap.read()
    img, bboxs = detector.findFaces(img)

    current_face_ids = []

    for i, face in enumerate(bboxs):
        face_id = i  # simple ID based on order
        current_face_ids.append(face_id)

        center_x, center_y = face['center']
        w, h = face['bbox'][2], face['bbox'][3]

        # Map 2D center to 3D coordinates
        x = (center_x - 320) * x_sensitivity
        y = -(center_y - 240) * y_sensitivity
        z = (200 - h) * z_sensitivity

        # Initialize data if new face
        if face_id not in faces_data:
            faces_data[face_id] = {
                "cube": box(pos=vector(x, y, z), size=vector(3,3,3), color=random_color()),
                "x_history": [],
                "y_history": [],
                "z_history": []
            }

        # Append to history for smoothing
        data = faces_data[face_id]
        data['x_history'].append(x)
        data['y_history'].append(y)
        data['z_history'].append(z)

        if len(data['x_history']) > history_length:
            data['x_history'].pop(0)
            data['y_history'].pop(0)
            data['z_history'].pop(0)

        # Moving average for smooth motion
        x_avg = sum(data['x_history'])/len(data['x_history'])
        y_avg = sum(data['y_history'])/len(data['y_history'])
        z_avg = sum(data['z_history'])/len(data['z_history'])

        # Update cube position
        data['cube'].pos = vector(x_avg, y_avg, z_avg)

        # Draw rectangle around face in OpenCV window with matching color
        bgr_color = (int(data['cube'].color.x*255),
                     int(data['cube'].color.y*255),
                     int(data['cube'].color.z*255))
        x1, y1, w1, h1 = face['bbox']
        cv2.rectangle(img, (x1, y1), (x1 + w1, y1 + h1), bgr_color, 2)

    # Remove cubes for faces that disappeared
    for face_id in list(faces_data.keys()):
        if face_id not in current_face_ids:
            faces_data[face_id]['cube'].visible = False
            del faces_data[face_id]

    cv2.imshow("Webcam", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
