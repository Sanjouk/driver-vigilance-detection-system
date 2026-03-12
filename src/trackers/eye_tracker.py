import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# Отключаем защитную паузу pyautogui, чтобы курсор двигался мгновенно
pyautogui.FAILSAFE = False

# Настройки Mediapipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Точки глаза для относительных координат (устойчивость к движению головы)
LEFT_EYE_INDICES = [33, 133, 159, 145]  # лево, право, верх, низ
PUPIL_INDEX = 468

# Переменные состояния
calibration_points = []
is_calibrated = False
calibration_step = 0
# Точки калибровки в координатах окна (будут пересчитаны под ваш экран)
targets = [(50, 50), (1230, 50), (1230, 750), (50, 750)]

# Для сглаживания движения
smooth_x, smooth_y = 0, 0
alpha = 0.2  # Коэффициент сглаживания (0.1 - плавно, 0.9 - быстро)


def get_eye_features(landmarks):
    """Вычисляет позицию зрачка относительно границ глаза"""
    p = landmarks[PUPIL_INDEX]
    l, r = landmarks[33], landmarks[133]
    t, b = landmarks[159], landmarks[145]

    # Вычисляем относительное положение (0.0 - 1.0)
    rel_x = (p.x - l.x) / (r.x - l.x)
    rel_y = (p.y - t.y) / (b.y - t.y)
    return np.array([rel_x, rel_y], dtype="float32")


cap = cv2.VideoCapture(0)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

print("ПРОГРАММА ЗАПУЩЕНА")
print("1. Смотрите на красную точку.")
print("2. Нажимайте 'C' для фиксации взгляда.")
print("3. Повторите для всех 4 углов.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Улучшение картинки для слабого освещения
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b_chan = cv2.split(lab)
    l = clahe.apply(l)
    frame_enhanced = cv2.cvtColor(cv2.merge((l, a, b_chan)), cv2.COLOR_LAB2BGR)

    results = face_mesh.process(cv2.cvtColor(frame_enhanced, cv2.COLOR_BGR2RGB))

    if results.multi_face_landmarks:
        mesh_points = results.multi_face_landmarks[0].landmark
        eye_pos = get_eye_features(mesh_points)

        if not is_calibrated:
            # РЕЖИМ КАЛИБРОВКИ
            tx, ty = targets[calibration_step]
            cv2.circle(frame, (tx, ty), 15, (0, 0, 255), -1)
            cv2.putText(frame, f"Look here and press 'C' [{calibration_step + 1}/4]",
                        (tx, ty - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                calibration_points.append(eye_pos)
                calibration_step += 1
                if calibration_step == 4:
                    # Создаем матрицу трансформации
                    src = np.array(calibration_points, dtype="float32")
                    dst = np.array([(0, 0), (1920, 0), (1920, 1080), (0, 1080)], dtype="float32")  # Цель - весь экран
                    M, _ = cv2.findHomography(src, dst)
                    is_calibrated = True
                    print("Калибровка завершена!")
        else:
            # РЕЖИМ РАБОТЫ
            input_pt = np.array([[eye_pos]], dtype="float32")
            gaze_pt = cv2.perspectiveTransform(input_pt, M)
            target_x, target_y = gaze_pt[0][0]

            # Экспоненциальное сглаживание
            smooth_x = alpha * target_x + (1 - alpha) * smooth_x
            smooth_y = alpha * target_y + (1 - alpha) * smooth_y

            # Визуализация на экране предпросмотра
            cv2.circle(frame, (int(target_x / 2), int(target_y / 2)), 10, (255, 0, 0), -1)

    cv2.imshow('Advanced Eye Tracker', frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC для выхода
        break

cap.release()
cv2.destroyAllWindows()