import cv2
import mediapipe as mp
import numpy as np
import time

# =========================
# НАСТРОЙКИ
# =========================
PITCH_THRESHOLD = 15   # наклон головы вниз (градусы)
YAW_THRESHOLD = 20     # поворот головы в сторону
WARNING_DELAY = 1.5   # секунд до показа предупреждения

# =========================
# MediaPipe
# =========================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =========================
# 3D модель лица (мм)
# =========================
model_points = np.array([
    (0.0, 0.0, 0.0),             # Нос
    (0.0, -330.0, -65.0),        # Подбородок
    (-225.0, 170.0, -135.0),     # Левый глаз
    (225.0, 170.0, -135.0),      # Правый глаз
    (-150.0, -150.0, -125.0),    # Левый угол рта
    (150.0, -150.0, -125.0)      # Правый угол рта
], dtype=np.float64)

# Индексы ключевых точек MediaPipe
LANDMARKS = [1, 152, 33, 263, 61, 291]

# =========================
# ФУНКЦИЯ ПОЛУЧЕНИЯ УГЛОВ
# =========================
def rotationMatrixToEulerAngles(R):
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(R[2, 1], R[2, 2])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = np.arctan2(R[1, 0], R[0, 0])
    else:
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = 0

    return np.degrees([pitch, yaw, roll])

# =========================
# КАМЕРА
# =========================
cap = cv2.VideoCapture(0)

warning_start = None

# =========================
# ОСНОВНОЙ ЦИКЛ
# =========================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0]
        image_points = []

        for idx in LANDMARKS:
            lm = face.landmark[idx]
            image_points.append([lm.x * w, lm.y * h])

        image_points = np.array(image_points, dtype=np.float64)

        # Камера (приближённая)
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        dist_coeffs = np.zeros((4, 1))

        # solvePnP
        success, rvec, tvec = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            rmat, _ = cv2.Rodrigues(rvec)
            pitch, yaw, roll = rotationMatrixToEulerAngles(rmat)

            # =========================
            # ВИЗУАЛИЗАЦИЯ
            # =========================
            cv2.putText(frame, f"Pitch: {pitch:.1f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Yaw: {yaw:.1f}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Roll: {roll:.1f}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Линия носа
            nose_3d = np.array([(0, 0, 1000.0)])
            nose_2d, _ = cv2.projectPoints(
                nose_3d, rvec, tvec, camera_matrix, dist_coeffs
            )
            p1 = tuple(image_points[0].astype(int))
            p2 = tuple(nose_2d[0][0].astype(int))
            cv2.line(frame, p1, p2, (255, 0, 0), 2)

            # =========================
            # ЛОГИКА ПРЕДУПРЕЖДЕНИЯ
            # =========================
            danger = abs(pitch) > PITCH_THRESHOLD or abs(yaw) > YAW_THRESHOLD

            if danger:
                if warning_start is None:
                    warning_start = time.time()

                elapsed = time.time() - warning_start
                if elapsed > WARNING_DELAY:
                    cv2.putText(frame, "WARNING!", (200, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
            else:
                warning_start = None

    cv2.imshow("Head Pose Estimation", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
