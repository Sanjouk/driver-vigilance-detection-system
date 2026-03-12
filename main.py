import cv2
import mediapipe as mp
import numpy as np
import time
from collections import defaultdict
import os

# MediaPipe Tasks API imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Try to import face_recognition, fallback to simple tracking if not available
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("Warning: face_recognition library not found. Install with: pip install face_recognition")
    print("Falling back to position-based tracking.")

# ------------------ INITIALIZATION (Tasks API) ------------------
base_options_face = python.BaseOptions(model_asset_path='models/face_landmarker.task')
options_face = vision.FaceLandmarkerOptions(
    base_options=base_options_face,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=5,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
face_landmarker = vision.FaceLandmarker.create_from_options(options_face)

base_options_hands = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
options_hands = vision.HandLandmarkerOptions(
    base_options=base_options_hands,
    num_hands=10,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
hand_landmarker = vision.HandLandmarker.create_from_options(options_hands)

# For drawing, we'll still use some drawing utils if available or implement simply
mp_drawing = mp.solutions.drawing_utils if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'drawing_utils') else None
mp_hands = mp.solutions.hands if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'hands') else None

# Landmark indices for EAR (MediaPipe Face Mesh indices remain the same)
# Left eye: [159, 145, 33, 133], Right eye: [386, 374, 362, 263]

# ------------------ SETTINGS & STATE ------------------
EAR_THRESHOLD = 0.19 # Eye Aspect Ratio threshold for blink detection
BLINK_RPM_THRESHOLD = 20  # Blinks per minute threshold for tired detection
CONSECUTIVE_FRAMES = 1  # Frames eyes must be closed to register blink

# Dictionary to store all person data
people_data = {}
next_person_id = 0

# Face recognition settings
FACE_MATCH_THRESHOLD = 0.6  # Lower = more strict matching (0.0 to 1.0)
KNOWN_FACE_ENCODINGS = []  # Store known face encodings
KNOWN_FACE_IDS = []  # Store corresponding person IDs

# ------------------ HELPER FUNCTIONS ------------------
def get_ear(landmarks, top, bottom, left, right):
    """Calculate Eye Aspect Ratio (EAR)"""
    t = np.array([landmarks[top].x, landmarks[top].y])
    b = np.array([landmarks[bottom].x, landmarks[bottom].y])
    l = np.array([landmarks[left].x, landmarks[left].y])
    r = np.array([landmarks[right].x, landmarks[right].y])
    vertical_dist = np.linalg.norm(t - b)
    horizontal_dist = np.linalg.norm(l - r)
    if horizontal_dist == 0:
        return 1.0
    return vertical_dist / horizontal_dist


def get_face_center(landmarks, width, height):
    """Get the center point of a face"""
    # Use nose tip (landmark 1) as face center reference
    nose_x = landmarks[1].x * width
    nose_y = landmarks[1].y * height
    return (nose_x, nose_y)


def calculate_gaze_direction(iris_landmark, eye_corner_left, eye_corner_right, width):
    """Calculate gaze direction based on iris position relative to eye corners"""
    iris_x = iris_landmark.x * width
    left_x = eye_corner_left.x * width
    right_x = eye_corner_right.x * width
    
    eye_width = right_x - left_x
    if eye_width == 0:
        return 0, 0
    
    # Normalize iris position: 0.0 = left, 0.5 = center, 1.0 = right
    normalized_pos = (iris_x - left_x) / eye_width
    
    # Calculate gaze direction vector
    # -1.0 = looking left, 0.0 = center, 1.0 = looking right
    gaze_x = (normalized_pos - 0.5) * 2.0
    
    return gaze_x, normalized_pos


def count_fingers(hand_lms, handedness_label):
    """Count the number of extended fingers"""
    # MediaPipe Hand landmarks indices
    tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
    count = 0
    
    # Check fingers (y-axis comparison)
    for tip in tips:
        if hand_lms[tip].y < hand_lms[tip - 2].y:
            count += 1
    
    # Check thumb (x-axis comparison, depends on hand label)
    thumb_tip = hand_lms[4].x
    thumb_ip = hand_lms[3].x
    if handedness_label == "Left":  # Left hand in mirrored view
        if thumb_tip > thumb_ip:
            count += 1
    else:  # Right hand
        if thumb_tip < thumb_ip:
            count += 1
    
    return count


def associate_hands_to_faces(face_centers, hand_results, width, height):
    """Associate detected hands with the nearest face"""
    hand_face_associations = {}
    
    if not hand_results.hand_landmarks:
        return hand_face_associations

    for hand_idx, hand_lms in enumerate(hand_results.hand_landmarks):
        # Get hand center (wrist landmark - index 0)
        wrist_x = hand_lms[0].x * width
        wrist_y = hand_lms[0].y * height
        
        # Find nearest face
        min_dist = float('inf')
        nearest_face_idx = None
        
        for face_idx, face_center in face_centers.items():
            dist = np.sqrt((wrist_x - face_center[0])**2 + (wrist_y - face_center[1])**2)
            # Only associate if hand is reasonably close (within 300 pixels)
            if dist < 300 and dist < min_dist:
                min_dist = dist
                nearest_face_idx = face_idx
        
        if nearest_face_idx is not None:
            if nearest_face_idx not in hand_face_associations:
                hand_face_associations[nearest_face_idx] = []
            hand_face_associations[nearest_face_idx].append(hand_idx)
    
    return hand_face_associations


def get_fatigue_status(blink_rpm):
    """Determine fatigue status based on blink rate"""
    if blink_rpm > BLINK_RPM_THRESHOLD:
        return "TIRED"
    elif blink_rpm > BLINK_RPM_THRESHOLD * 0.7:
        return "GETTING TIRED"
    else:
        return "ALERT"


def extract_face_encoding_from_landmarks(face_landmarks, frame_rgb, width, height):
    """Extract face encoding using face_recognition from landmarks"""
    if not FACE_RECOGNITION_AVAILABLE:
        return None
    
    try:
        # Get face bounding box from landmarks
        x_coords = [lm.x * width for lm in face_landmarks]
        y_coords = [lm.y * height for lm in face_landmarks]
        
        # Add padding
        padding = 20
        top = max(0, int(min(y_coords)) - padding)
        right = min(width, int(max(x_coords)) + padding)
        bottom = min(height, int(max(y_coords)) + padding)
        left = max(0, int(min(x_coords)) - padding)
        
        # Extract face region
        face_image = frame_rgb[top:bottom, left:right]
        
        if face_image.size == 0:
            return None
        
        # Get face encodings (128-dimensional vector)
        face_encodings = face_recognition.face_encodings(face_image)
        
        if len(face_encodings) > 0:
            return face_encodings[0]
        return None
    except Exception as e:
        return None


def identify_or_assign_person(face_encoding, face_center):
    """Identify person using face encoding or assign new ID"""
    global next_person_id
    
    if face_encoding is None:
        return identify_by_position(face_center)
    
    if len(KNOWN_FACE_ENCODINGS) > 0:
        face_distances = face_recognition.face_distance(KNOWN_FACE_ENCODINGS, face_encoding)
        best_match_index = np.argmin(face_distances)
        best_match_distance = face_distances[best_match_index]
        
        if best_match_distance < FACE_MATCH_THRESHOLD:
            person_id = KNOWN_FACE_IDS[best_match_index]
            KNOWN_FACE_ENCODINGS[best_match_index] = (
                KNOWN_FACE_ENCODINGS[best_match_index] * 0.8 + face_encoding * 0.2
            )
            return person_id
    
    person_id = next_person_id
    next_person_id += 1
    KNOWN_FACE_ENCODINGS.append(face_encoding)
    KNOWN_FACE_IDS.append(person_id)
    return person_id


def identify_by_position(face_center):
    """Fallback: identify person by position"""
    global next_person_id
    min_dist = float('inf')
    nearest_person_id = None
    
    for person_id, person_data in people_data.items():
        if person_data.get("face_center") is not None:
            dist = np.sqrt(
                (face_center[0] - person_data["face_center"][0])**2 + 
                (face_center[1] - person_data["face_center"][1])**2
            )
            if dist < 150 and dist < min_dist:
                min_dist = dist
                nearest_person_id = person_id
    
    if nearest_person_id is not None:
        return nearest_person_id
    
    person_id = next_person_id
    next_person_id += 1
    return person_id


# ------------------ MAIN LOOP ------------------
cap = cv2.VideoCapture(0)
frame_count = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)  # Mirror the frame
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # MediaPipe Tasks API requires mp.Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Process faces and hands
    face_landmarker_result = face_landmarker.detect(mp_image)
    hand_landmarker_result = hand_landmarker.detect(mp_image)

    current_time = time.time()
    face_centers = {}
    current_frame_person_ids = set()
    
    # 1. PROCESS ALL FACES
    if face_landmarker_result.face_landmarks:
        for face_idx, lms in enumerate(face_landmarker_result.face_landmarks):
            # lms is a list of Landmark objects
            face_center = get_face_center(lms, w, h)
            
            face_encoding = None
            if FACE_RECOGNITION_AVAILABLE:
                face_encoding = extract_face_encoding_from_landmarks(lms, rgb_frame, w, h)
            
            person_id = identify_or_assign_person(face_encoding, face_center)
            current_frame_person_ids.add(person_id)
            
            if person_id not in people_data:
                people_data[person_id] = {
                    "face_encoding": face_encoding,
                    "blink_times": [],
                    "is_closed": False,
                    "closed_frames": 0,
                    "hands": [],
                    "total_fingers": 0,
                    "face_center": None,
                    "last_seen": current_time,
                    "name": f"Person {person_id + 1}"
                }
            
            person_data = people_data[person_id]
            person_data["last_seen"] = current_time
            person_data["face_center"] = face_center
            if face_encoding is not None:
                person_data["face_encoding"] = face_encoding
            face_centers[person_id] = face_center
            
            # Use original landmarks for calculations
            # Left eye: top=159, bottom=145, left=33, right=133
            # Right eye: top=386, bottom=374, left=362, right=263
            left_ear = get_ear(lms, 159, 145, 33, 133)
            right_ear = get_ear(lms, 386, 374, 362, 263)

            left_closed = left_ear < EAR_THRESHOLD
            right_closed = right_ear < EAR_THRESHOLD
            both_closed = left_closed and right_closed
            
            if both_closed:
                eye_msg = "BOTH CLOSED"
                person_data["closed_frames"] += 1
                if not person_data["is_closed"] and person_data["closed_frames"] >= CONSECUTIVE_FRAMES:
                    person_data["blink_times"].append(current_time)
                    person_data["is_closed"] = True
            elif left_closed:
                eye_msg = "LEFT CLOSED"
                person_data["is_closed"] = False
                person_data["closed_frames"] = 0
            elif right_closed:
                eye_msg = "RIGHT CLOSED"
                person_data["is_closed"] = False
                person_data["closed_frames"] = 0
            else:
                eye_msg = "BOTH OPEN"
                person_data["is_closed"] = False
                person_data["closed_frames"] = 0

            person_data["blink_times"] = [t for t in person_data["blink_times"] if current_time - t < 60]
            blink_rpm = len(person_data["blink_times"])
            fatigue_status = get_fatigue_status(blink_rpm)

            # Gaze Detection (Iris landmarks: 468-472 for left, 473-477 for right)
            # Note: The model must be face_landmarker with iris refinement enabled (which we did by default in the new API)
            try:
                left_iris = lms[468]
                right_iris = lms[473]
                
                left_gaze_x, _ = calculate_gaze_direction(left_iris, lms[33], lms[133], w)
                right_gaze_x, _ = calculate_gaze_direction(right_iris, lms[362], lms[263], w)
                avg_gaze_x = (left_gaze_x + right_gaze_x) / 2.0
                gaze_msg = 'Left' if avg_gaze_x < -0.2 else 'Right' if avg_gaze_x > 0.2 else 'Center'
            except (IndexError, AttributeError):
                avg_gaze_x = 0
                gaze_msg = "Unknown"

            # Draw indications
            # Left Eye
            l_ix, l_iy = int(lms[468].x * w), int(lms[468].y * h)
            cv2.circle(frame, (l_ix, l_iy), 12, (0, 0, 255) if left_closed else (0, 255, 0), 2)
            # Right Eye
            r_ix, r_iy = int(lms[473].x * w), int(lms[473].y * h)
            cv2.circle(frame, (r_ix, r_iy), 12, (0, 0, 255) if right_closed else (0, 255, 0), 2)
            
            # Gaze lines
            line_len = 100
            cv2.line(frame, (l_ix, l_iy), (int(l_ix + avg_gaze_x*line_len), l_iy), (255, 255, 0), 3)
            cv2.line(frame, (r_ix, r_iy), (int(r_ix + avg_gaze_x*line_len), r_iy), (255, 255, 0), 3)

            # Info panel
            text_x = int(lms[10].x * w)
            text_y = int(lms[10].y * h) - 80
            info_lines = [
                person_data["name"],
                f"ID: {person_id}",
                f"Eyes: {eye_msg}",
                f"Blinks/min: {blink_rpm}",
                f"Status: {fatigue_status}",
                f"Gaze: {gaze_msg}"
            ]
            
            cv2.rectangle(frame, (text_x-120, text_y-10), (text_x+120, text_y+160), (0,0,0), -1)
            cv2.rectangle(frame, (text_x-120, text_y-10), (text_x+120, text_y+160), (255,255,255), 2)
            
            for i, line in enumerate(info_lines):
                color = (0,0,255) if "TIRED" in line else (0,255,0) if "ALERT" in line else (255,255,255)
                cv2.putText(frame, line, (text_x-110, text_y + 25 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 2. PROCESS HANDS
    if hand_landmarker_result.hand_landmarks:
        hand_face_map = associate_hands_to_faces(face_centers, hand_landmarker_result, w, h)
        
        for person_id in people_data:
            people_data[person_id]["hands"] = []
            people_data[person_id]["total_fingers"] = 0

        for hand_idx, hand_lms in enumerate(hand_landmarker_result.hand_landmarks):
            person_id = next((pid for pid, indices in hand_face_map.items() if hand_idx in indices), None)
            
            # Handedness
            handedness = hand_landmarker_result.handedness[hand_idx][0]
            finger_count = count_fingers(hand_lms, handedness.category_name)
            
            # Simple hand drawing (since mp_drawing solutions might be gone)
            for lm in hand_lms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (255, 0, 255), -1)
            
            if person_id is not None and person_id in people_data:
                people_data[person_id]["hands"].append({"finger_count": finger_count})
                people_data[person_id]["total_fingers"] += finger_count
                
                # Draw finger count near hand
                wrist = hand_lms[0]
                cv2.putText(frame, f"{handedness.label}: {finger_count}", 
                           (int(wrist.x*w), int(wrist.y*h)-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Cleanup old data
    people_to_remove = [pid for pid, d in people_data.items() if current_time - d["last_seen"] > 5.0]
    for pid in people_to_remove:
        del people_data[pid]
        if pid in KNOWN_FACE_IDS:
            idx = KNOWN_FACE_IDS.index(pid)
            KNOWN_FACE_IDS.pop(idx)
            KNOWN_FACE_ENCODINGS.pop(idx)

    cv2.putText(frame, f"People: {len(face_centers)}/5", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow("Driver Vigilance Detection System", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
