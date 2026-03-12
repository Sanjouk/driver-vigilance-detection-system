import cv2
import mediapipe as mp
import math

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# Indices for Eyes and Mouth
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [13, 14, 78, 308]


def get_aspect_ratio(landmarks, points):
    # Calculate vertical distance
    p1 = landmarks[points[1]]
    p2 = landmarks[points[5]] if len(points) > 4 else landmarks[points[1]]
    p3 = landmarks[points[2]]
    p4 = landmarks[points[4]] if len(points) > 4 else landmarks[points[3]]

    dist_v = math.dist((p1.x, p1.y), (p2.x, p2.y)) + math.dist((p3.x, p3.y), (p4.x, p4.y))
    # Calculate horizontal distance
    dist_h = math.dist((landmarks[points[0]].x, landmarks[points[0]].y),
                       (landmarks[points[3]].x, landmarks[points[3]].y))
    return dist_v / (2.0 * dist_h)


cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success: break

    # Convert to RGB for MediaPipe
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # 1. Draw all facial lines (Mesh)
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1))

            landmarks = face_landmarks.landmark

            # 2. Eye Detection
            left_ear = get_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = get_aspect_ratio(landmarks, RIGHT_EYE)
            ear = (left_ear + right_ear) / 2.0

            # 3. Yawn Detection (Mouth)
            m_top, m_bottom = landmarks[13], landmarks[14]
            mar = math.dist((m_top.x, m_top.y), (m_bottom.x, m_bottom.y))

            # Display Status
            status = "Eyes Open"
            if ear < 0.20: status = "Eyes Closed"

            yawn_status = "Not Yawning"
            if mar > 0.05: yawn_status = "YAWNING!"

            cv2.putText(image, f"{status}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(image, f"Mouth: {yawn_status}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow('Drowsiness & Yawn Detector', image)
    if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()