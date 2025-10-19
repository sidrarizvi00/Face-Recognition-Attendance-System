import os
import cv2
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = "model.pkl"

# ---- Utility: extract face crop -> small grayscale vector (embedding) ----
def crop_face_and_embed(bgr_image, detection):
    h, w = bgr_image.shape[:2]
    bbox = detection.location_data.relative_bounding_box
    x1 = int(max(0, bbox.xmin * w))
    y1 = int(max(0, bbox.ymin * h))
    x2 = int(min(w, (bbox.xmin + bbox.width) * w))
    y2 = int(min(h, (bbox.ymin + bbox.height) * h))
    if x2 <= x1 or y2 <= y1:
        return None
    face = bgr_image[y1:y2, x1:x2]
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, (32,32), interpolation=cv2.INTER_AREA)
    emb = face.flatten().astype(np.float32) / 255.0
    return emb

def extract_embedding_for_image(stream_or_bytes):
    # accepts a file-like stream (werkzeug FileStorage.stream)
    import mediapipe as mp
    mp_face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    # read image from stream into numpy BGR
    data = stream_or_bytes.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    results = mp_face.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not results.detections:
        return None
    emb = crop_face_and_embed(img, results.detections[0])
    return emb

# ---- Load model helpers ----
def load_model_if_exists():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict_with_model(clf, emb):
    # returns label and confidence (max probability)
    proba = clf.predict_proba([emb])[0]
    idx = np.argmax(proba)
    label = clf.classes_[idx]
    conf = float(proba[idx])
    return label, conf

# ---- Server-side liveness check from multiple frames ----
def _ear_from_landmarks(lm, left=True):
    # indices based on MediaPipe Face Mesh topology
    idx = [33,160,158,133,153,144] if left else [263,387,385,362,380,373]
    try:
        p = [lm[i] for i in idx]
    except Exception:
        return None
    def dist(a,b):
        return float(np.hypot(a.x-b.x, a.y-b.y))
    denom = 2.0 * dist(p[0], p[3])
    if denom <= 1e-6:
        return None
    ear = (dist(p[1],p[5]) + dist(p[2],p[4])) / denom
    return float(ear)

def _mouth_open_measure(lm):
    try:
        a = lm[13]  # upper lip
        b = lm[14]  # lower lip
        return float(np.hypot(a.x-b.x, a.y-b.y))
    except Exception:
        return 0.0

def analyze_liveness_from_images(images_bytes):
    """
    images_bytes: list of bytes-like, captured within ~1s.
    Returns (passed: bool, info: dict)
    Criteria:
      - motion: average landmark displacement across consecutive frames > threshold
      - activity: either one blink (EAR dip and rise) or mouth opens beyond threshold once
    """
    if not images_bytes or len(images_bytes) < 3:
        return False, {"reason": "insufficient frames"}
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
    landmarks_seq = []
    ears = []
    mouths = []
    for b in images_bytes:
        arr = np.frombuffer(b, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = fm.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        lm = res.multi_face_landmarks[0].landmark if (res.multi_face_landmarks and len(res.multi_face_landmarks)>0) else None
        landmarks_seq.append(lm)
        if lm:
            le = _ear_from_landmarks(lm, True)
            re = _ear_from_landmarks(lm, False)
            if le is not None and re is not None:
                ears.append((le+re)/2.0)
            else:
                ears.append(None)
            mouths.append(_mouth_open_measure(lm))
        else:
            ears.append(None)
            mouths.append(0.0)
    # motion
    motion_sum = 0.0
    motion_cnt = 0
    for i in range(1, len(landmarks_seq)):
        a = landmarks_seq[i-1]
        b = landmarks_seq[i]
        if not a or not b:
            continue
        # sample first 50 points
        n = min(len(a), len(b), 50)
        disp = 0.0
        for j in range(n):
            disp += float(np.hypot(a[j].x - b[j].x, a[j].y - b[j].y))
        motion_sum += disp / n
        motion_cnt += 1
    avg_motion = (motion_sum / motion_cnt) if motion_cnt else 0.0

    # blink detection: look for sequence high -> low -> high (dip & rise)
    blink = False
    seq_ear = [e for e in ears if e is not None]
    if len(seq_ear) >= 3:
        hi = 0
        lo = 0
        state = 'start'
        for val in seq_ear:
            if state == 'start' and val > 0.23:
                state = 'hi'
            elif state == 'hi' and val < 0.18:
                state = 'lo'
            elif state == 'lo' and val > 0.23:
                blink = True
                break
    # mouth dynamic: require a clear change across frames (open/close)
    mouth_open = False
    if mouths:
        mmin, mmax = float(min(mouths)), float(max(mouths))
        mouth_open = (mmax - mmin) > 0.01

    passed = (avg_motion > 0.004) and (blink or mouth_open)
    return passed, {"avg_motion": avg_motion, "blink": blink, "mouth_open": mouth_open}

# ---- Training function used in background ----
def train_model_background(dataset_dir, progress_callback=None):
    """
    dataset_dir/
        student_id/
            img1.jpg
            img2.jpg
    progress_callback(progress_percent, message) -> optional
    """
    import mediapipe as mp
    mp_face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

    X = []
    y = []
    student_dirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    total_students = max(1, len(student_dirs))
    processed = 0

    for sid in student_dirs:
        folder = os.path.join(dataset_dir, sid)
        files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png"))]
        for fn in files:
            path = os.path.join(folder, fn)
            img = cv2.imread(path)
            if img is None:
                continue
            results = mp_face.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not results.detections:
                continue
            emb = crop_face_and_embed(img, results.detections[0])
            if emb is None:
                continue
            X.append(emb)
            y.append(int(sid))
        processed += 1
        if progress_callback:
            pct = int((processed/total_students)*80)  # training progress up to 80% during feature extraction
            progress_callback(pct, f"Processed {processed}/{total_students} students")

    if len(X) == 0:
        if progress_callback:
            progress_callback(0, "No training data found")
        return

    # convert
    X = np.stack(X)
    y = np.array(y)

    # fit RandomForest
    if progress_callback:
        progress_callback(85, "Training RandomForest...")
    clf = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)
    clf.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)

    if progress_callback:
        progress_callback(100, "Training complete")
