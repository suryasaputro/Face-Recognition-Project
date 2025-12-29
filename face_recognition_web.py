r"""
FACE RECOGNITION WEB GUI - Flask Version
==========================================

Web-based GUI untuk Face Recognition yang bisa dibuka di browser.

Cara menjalankan:
$ python face_recognition_web.py 2>nul

Atau gunakan:
$ python run.py

Kemudian buka: http://localhost:5000
"""

import sys
import os

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import io
    import ctypes
    
    # Encode UTF-8
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    
    # Suppress Windows error dialogs
    ctypes.windll.kernel32.SetErrorMode(0x0001)

# Environment variables for TensorFlow/MediaPipe silence
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_VLOG_LEVEL'] = '3'
os.environ['GRPC_VERBOSITY'] = 'none'
os.environ['GLOG_minloglevel'] = '3'

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Import MediaPipe and TensorFlow
from flask import Flask, render_template, jsonify, request, Response, send_from_directory
from flask_cors import CORS
import cv2
import threading
import queue
import logging
from pathlib import Path
import mediapipe as mp
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from firebase_config import init_firebase, save_face_detection
from datetime import datetime
import base64
import json
import pickle

# Suppress all Python-level warnings
logging.getLogger('tensorflow').setLevel(logging.CRITICAL)
logging.getLogger('mediapipe').setLevel(logging.CRITICAL)

app = Flask(__name__)
CORS(app)

CSS_FOLDER = Path(__file__).parent / 'templates' / 'css'

@app.route('/css/<path:filename>')
def template_css(filename):
    return send_from_directory(CSS_FOLDER, filename)

# Suppress Flask logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# Data
dataset_path = Path(__file__).parent / 'dataset'
model_path = Path(__file__).parent / 'models' / 'face_recognition_model.pkl'
known_face_embeddings = []
known_face_names = []
cap = None
is_running = False
detection_lock = threading.Lock()  # Lock untuk current_detection
recognition_queue = queue.Queue(maxsize=300)  # Larger queue untuk realtime
detection_history = []
current_detection = {"name": "--", "confidence": 0.0, "timestamp": "--"}
current_frame = None
frame_lock = threading.Lock()


def _json_safe_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value

# MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# Haar Cascade for face detection (SAME as training)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Firebase
firebase_initialized = False


def extract_face_feature_hog(face_roi):
    """Extract HOG feature dari face ROI (same as test_accuracy.py)"""
    try:
        original_size = face_roi.shape[:2]
        face_roi = cv2.resize(face_roi, (128, 128))
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Gamma correction
        gamma = 1.2
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gray = cv2.LUT(gray, table)
        
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # HOG
        hog = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (16, 16), 9)
        hog_features = hog.compute(gray).flatten()
        
        return hog_features.astype(np.float32)
    except Exception as e:
        return None


def get_face_embedding(face_landmarks):
    """Extract face embedding dari landmarks"""
    embedding = []
    for landmark in face_landmarks:
        embedding.extend([landmark.x, landmark.y, landmark.z])
    return np.array(embedding)


def load_dataset():
    """Load embeddings dari face_recognition_model.pkl (ALL original embeddings)"""
    global known_face_embeddings, known_face_names

    known_face_embeddings = []
    known_face_names = []
    
    if not model_path.exists():
        return {"status": "error", "message": "Model file not found"}

    print("[INFO] Loading embeddings from model file...")

    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except Exception as e:
        return {"status": "error", "message": f"Error loading model: {e}"}

    # Load ALL embeddings (bukan mean, langsung pakai semua)
    if 'known_embeddings' in model and isinstance(model['known_embeddings'], list):
        # New format: list of all embeddings
        known_face_embeddings = model['known_embeddings']
        known_face_names = model['known_labels']
    else:
        # Old format: dict of mean embeddings per person
        for person_name in model.get('known_names', []):
            embedding = model['known_embeddings'].get(person_name)
            if embedding is not None:
                known_face_embeddings.append(embedding)
                known_face_names.append(person_name)

    if not known_face_embeddings:
        return {"status": "error", "message": "No embeddings found in model"}

    known_face_embeddings = np.array(known_face_embeddings, dtype=np.float32)
    known_face_names = np.array(known_face_names)

    unique_persons = len(set(known_face_names))
    total_embeddings = len(known_face_embeddings)
    
    print(f"[OK] Loaded {total_embeddings} embeddings for {unique_persons} persons from dataset")
    return {
        "status": "success",
        "persons": unique_persons,
        "embeddings": total_embeddings,
        "message": f"Loaded {total_embeddings} embeddings for {unique_persons} persons from dataset"
    }


def recognition_thread():
    """Separate thread untuk face recognition (non-blocking)"""
    global is_running, current_detection, detection_history, recognition_queue, detection_lock
    
    last_recognized_name = None
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    while is_running:
        try:
            # Get face ROI dari queue dengan timeout
            try:
                face_roi, box_coords = recognition_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            
            try:
                # Extract HOG feature (same as test_accuracy.py)
                current_embedding = extract_face_feature_hog(face_roi)
                
                if current_embedding is not None and len(known_face_embeddings) > 0:
                    # Calculate distances menggunakan norm (like test_recognition.py)
                    distances = []
                    for ref_embedding in known_face_embeddings:
                        dist = np.linalg.norm(current_embedding - ref_embedding)
                        distances.append(dist)
                    
                    distances = np.array(distances)
                    min_distance = np.min(distances)
                    min_index = np.argmin(distances)
                    
                    # Threshold dari test_recognition.py (optimal untuk mean embeddings)
                    threshold = 5.0
                    
                    # Tiered confidence based on distance
                    if min_distance < 3.0:
                        # Good match: 0.80-0.95
                        confidence = round(0.80 + (1 - min_distance/3.0) * 0.15, 2)
                    elif min_distance < 4.0:
                        # Okay match: 0.65-0.80
                        confidence = round(0.65 + (1 - (min_distance-3.0)/1.0) * 0.15, 2)
                    else:
                        # Borderline match: 0.50-0.65
                        confidence = round(0.50 + (1 - (min_distance-4.0)/1.0) * 0.15, 2)
                    
                    # Recognition dengan threshold yang sama seperti test_recognition.py
                    if min_distance < threshold:
                        person_name = known_face_names[min_index]
                        # Remove realtime trace logging
                        
                        # Update current detection SAFELY
                        with detection_lock:
                            current_detection["name"] = person_name
                            current_detection["confidence"] = confidence
                            current_detection["distance"] = round(min_distance, 2)
                            current_detection["timestamp"] = datetime.now().strftime("%H:%M:%S")
                        
                        # Add to history ONLY jika person beda dari terakhir
                        should_add_history = True
                        if detection_history:
                            last_entry = detection_history[-1]
                            if last_entry["name"] == person_name:
                                should_add_history = False
                        
                        if should_add_history:
                            history_msg = {
                                "timestamp": datetime.now().strftime("%H:%M:%S"),
                                "name": person_name,
                                "confidence": confidence,
                                "distance": round(min_distance, 2)
                            }
                            detection_history.append(history_msg)
                            # Print ke terminal saat ada deteksi baru
                            print(f"[DETECTED] {history_msg['timestamp']} | Name: {person_name:10} | Confidence: {confidence:.2f} | Distance: {min_distance:.3f}", flush=True)
                            if len(detection_history) > 50:
                                detection_history.pop(0)
                            
                            # Save to Firebase
                            if firebase_initialized:
                                save_face_detection(person_name, confidence)
                    else:
                        # Remove realtime trace logging
                        # No match - set to unknown
                        with detection_lock:
                            current_detection["name"] = "--"
                            current_detection["confidence"] = 0.0
                            current_detection["distance"] = round(min_distance, 2)
                            current_detection["timestamp"] = datetime.now().strftime("%H:%M:%S")
                
            except Exception as e:
                pass
        
        except Exception as e:
            import time
            time.sleep(0.1)
    
    is_running = False


def video_thread():
    """Thread untuk processing video - TIDAK BLOCK untuk recognition"""
    global is_running, current_detection, detection_history, current_frame, recognition_queue
    
    frame_count = 0
    detection_frame_interval = 10  # Detect face setiap 10 frame (~333ms @ 30 FPS, lebih stable)
    recognition_send_interval = 20  # Send recognition setiap 20 frame (~667ms)
    
    # Keep track of last detected faces for continuous drawing
    last_box = []
    last_box_time = 0  # Timestamp untuk clear stale boxes
    box_timeout = 30  # Keep boxes selama 30 frame (~1 detik) untuk smooth display
    last_person = "Unknown"
    last_confidence = 0.0
    
    while is_running:
        try:
            if cap is None:
                break
                
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            
            # FACE DETECTION using Haar Cascade (SAME as training!) - more frequent (every 5 frames)
            if frame_count % detection_frame_interval == 0:
                try:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    
                    # Apply CLAHE untuk improve contrast (better detection di berbagai lighting)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    gray = clahe.apply(gray)
                    
                    faces = face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=6,  # Lebih strict (5->6) untuk reduce flicker
                        minSize=(30, 30)
                    )
                    
                    if len(faces) > 0:
                        # Simple duplicate removal: keep larger boxes
                        faces_list = []
                        for (x, y, w, h) in faces:
                            # Check if this box overlaps with any already kept box
                            is_duplicate = False
                            for (kx, ky, kw, kh) in faces_list:
                                # Calculate intersection area
                                x_intersect = max(0, min(x+w, kx+kw) - max(x, kx))
                                y_intersect = max(0, min(y+h, ky+kh) - max(y, ky))
                                intersect_area = x_intersect * y_intersect
                                
                                # If overlap > 30%, consider it duplicate
                                if intersect_area > (w*h) * 0.3:
                                    is_duplicate = True
                                    break
                            
                            if not is_duplicate:
                                faces_list.append((x, y, w, h))
                        
                        detected_boxes = []
                        
                        # Process detected faces
                        for (x, y, w, h) in faces_list:
                            x_min, y_min = x, y
                            x_max, y_max = x + w, y + h
                            
                            box_coords = (x_min, y_min, x_max, y_max)
                            detected_boxes.append(box_coords)
                            
                            # Queue face ROI untuk recognition thread (non-blocking)
                            if frame_count % recognition_send_interval == 0:
                                face_roi = frame[y_min:y_max, x_min:x_max]
                                if face_roi.size > 0:
                                    try:
                                        recognition_queue.put_nowait((face_roi, box_coords))
                                    except queue.Full:
                                        pass
                        
                        last_box = detected_boxes
                        last_box_time = frame_count  # Update timestamp
                    else:
                        last_box = []
                        
                except Exception as e:
                    print(f"⚠️ Face detection error: {e}", flush=True)
            
            # Clear stale boxes (jangan keep ghost boxes lebih dari 15 frame)
            if last_box and (frame_count - last_box_time) > box_timeout:
                last_box = []
            
            # Draw box and name on EVERY frame (smooth display)
            if last_box:
                # Get latest detection from current_detection
                with detection_lock:
                    person_name = current_detection.get("name", "Unknown")
                    confidence = current_detection.get("confidence", 0.0)
                
                # Draw ALL boxes
                for box in last_box:
                    x_min, y_min, x_max, y_max = box
                    color = (0, 255, 0)  # GREEN
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 3)
                    
                    label = f"{person_name} ({confidence})"
                    label_y = max(y_min - 15, 15)
                    cv2.putText(frame, label, (x_min, label_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Save current frame
            with frame_lock:
                current_frame = frame.copy()
            
            frame_count += 1
            
        except Exception as e:
            break
    
    is_running = False

@app.route('/')
def index():
    """Halaman utama"""
    return render_template('index.html')


@app.route('/api/frame', methods=['GET'])
def api_frame():
    """Get current frame as base64 JPEG"""
    global current_frame
    
    if current_frame is None:
        return jsonify({"frame": None, "status": "no_frame", "error": "camera_not_started"})
    
    try:
        with frame_lock:
            # Reduce quality to 60% for faster encoding
            success, buffer = cv2.imencode('.jpg', current_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            if not success:
                return jsonify({"frame": None, "status": "encode_failed", "error": "cv2.imencode failed"})
            
            frame_data = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            "frame": frame_data,
            "status": "ok",
            "size": len(frame_data)
        })
    except Exception as e:
        return jsonify({
            "frame": None,
            "status": "error",
            "error": str(e)
        }), 500


@app.route('/api/test-frame', methods=['GET'])
def test_frame():
    """Test if current_frame is available"""
    global current_frame
    return jsonify({
        "has_frame": current_frame is not None,
        "frame_shape": str(current_frame.shape) if current_frame is not None else None
    })



@app.route('/api/dataset/load', methods=['POST'])
def api_load_dataset():
    """Load dataset"""
    result = load_dataset()
    return jsonify(result)


@app.route('/api/camera/start', methods=['POST'])
def api_start_camera():
    """Start camera"""
    global is_running, cap, firebase_initialized, detection_history, current_frame, recognition_queue
    
    if is_running:
        return jsonify({"status": "error", "message": "Camera already running"})
    
    if len(known_face_embeddings) == 0:
        return jsonify({"status": "error", "message": "Please load dataset first"})
    
    try:
        is_running = True
        
        # Try multiple camera indices to find available camera
        cap = None
        for camera_idx in range(5):
            test_cap = cv2.VideoCapture(camera_idx)
            if test_cap.isOpened():
                cap = test_cap
                print(f"✓ Camera found at index: {camera_idx}")
                break
            test_cap.release()
        
        # Check if camera opened successfully
        if cap is None or not cap.isOpened():
            is_running = False
            return jsonify({
                "status": "error", 
                "message": "Failed to open camera - check if it's being used by another app or plugged in"
            })
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        firebase_initialized = init_firebase()
        detection_history.clear()
        # Clear queue
        while not recognition_queue.empty():
            try:
                recognition_queue.get_nowait()
            except queue.Empty:
                break
        current_frame = None  # Reset frame buffer
        
        # Start video capture thread
        threading.Thread(target=video_thread, daemon=True).start()
        
        # Start face recognition thread (background processing)
        threading.Thread(target=recognition_thread, daemon=True).start()
        
        # Give threads time to initialize
        import time
        time.sleep(0.5)
        
        return jsonify({
            "status": "success",
            "message": "Camera started",
            "firebase": "online" if firebase_initialized else "offline"
        })
    except Exception as e:
        is_running = False
        return jsonify({
            "status": "error",
            "message": f"Camera error: {str(e)}"
        }), 500



@app.route('/api/camera/stop', methods=['POST'])
def api_stop_camera():
    """Stop camera"""
    global is_running, cap
    
    is_running = False
    if cap:
        cap.release()
    
    return jsonify({"status": "success", "message": "Camera stopped"})


@app.route('/api/status', methods=['GET'])
def api_status():
    """Get current status"""
    with detection_lock:
        current_det = {k: _json_safe_value(v) for k, v in current_detection.items()}
    
    return jsonify({
        "camera_running": is_running,
        "dataset_loaded": len(known_face_embeddings) > 0,
        "persons": len(set(known_face_names)),
        "embeddings": len(known_face_embeddings),
        "firebase": "online" if firebase_initialized else "offline",
        "current_detection": current_det
    })


@app.route('/api/history', methods=['GET'])
def api_history():
    """Get detection history"""
    # Sanitize numpy types before returning
    safe_history = [{k: _json_safe_value(v) for k, v in item.items()} for item in detection_history]
    return jsonify({"history": safe_history})


@app.route('/api/debug', methods=['GET'])
def api_debug():
    """Debug endpoint"""
    print(f"📍 DEBUG: current_detection = {current_detection}")
    return jsonify({
        "current_detection_raw": current_detection,
        "queue_size": recognition_queue.qsize(),
        "is_running": is_running
    })


if __name__ == '__main__':
    result = load_dataset()
    sys.stdout.flush()
    
    if result.get("status") != "success":
        print(f"[ERROR] {result.get('message')}")
    
    
    print("http://localhost:5000")
    sys.stdout.flush()
    
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
