r"""
FACE RECOGNITION WEB GUI - Flask Version
==========================================

Web-based GUI untuk Face Recognition yang bisa dibuka di browser.

Cara menjalankan:
$ python face_recognition_web.py

Kemudian buka: http://localhost:5000
"""

from flask import Flask, render_template, jsonify, request, Response, send_from_directory
from flask_cors import CORS
import cv2
import threading
import queue
import os
import logging
import sys
from pathlib import Path
import mediapipe as mp
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from firebase_config import init_firebase, save_face_detection
from datetime import datetime
import base64
import json

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('tensorflow').setLevel(logging.ERROR)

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
known_face_embeddings = []
known_face_names = []
cap = None
is_running = False
detection_lock = threading.Lock()  # Lock untuk current_detection
recognition_queue = queue.Queue(maxsize=150)  # Thread-safe queue
detection_history = []
current_detection = {"name": "--", "confidence": 0.0, "timestamp": "--"}
current_frame = None
frame_lock = threading.Lock()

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

# Firebase
firebase_initialized = False


def get_face_embedding(face_landmarks):
    """Extract face embedding dari landmarks"""
    embedding = []
    for landmark in face_landmarks:
        embedding.extend([landmark.x, landmark.y, landmark.z])
    return np.array(embedding)


def load_dataset():
    """Load dataset dari folder"""
    global known_face_embeddings, known_face_names
    
    known_face_embeddings = []
    known_face_names = []
    
    if not dataset_path.exists():
        return {"status": "error", "message": "Dataset folder not found"}
    
    person_count = 0
    total_embeddings = 0
    
    for person_folder in dataset_path.iterdir():
        if not person_folder.is_dir():
            continue
        
        person_name = person_folder.name
        photos = list(person_folder.glob('*.[jJ][pP]*'))
        
        if photos:
            person_embedding_count = 0
            for photo_path in photos:
                try:
                    image = cv2.imread(str(photo_path))
                    if image is None:
                        continue
                    
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(rgb_image)
                    
                    if results.multi_face_landmarks:
                        for face_landmarks in results.multi_face_landmarks:
                            embedding = get_face_embedding(face_landmarks.landmark)
                            known_face_embeddings.append(embedding)
                            known_face_names.append(person_name)
                            person_embedding_count += 1
                except Exception as e:
                    continue
            
            if person_embedding_count > 0:
                person_count += 1
                total_embeddings += person_embedding_count
    
    known_face_embeddings = np.array(known_face_embeddings) if known_face_embeddings else np.array([])
    
    if person_count > 0:
        return {
            "status": "success",
            "persons": person_count,
            "embeddings": total_embeddings,
            "message": f"Dataset loaded: {person_count} persons, {total_embeddings} embeddings"
        }
    else:
        return {"status": "error", "message": "No valid photos found in dataset"}


def recognition_thread():
    """Separate thread untuk face recognition (non-blocking)"""
    global is_running, current_detection, detection_history, recognition_queue, detection_lock
    
    last_recognized_name = None
    
    while is_running:
        try:
            # Get face ROI dari queue dengan timeout
            try:
                face_roi, box_coords = recognition_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            
            try:
                # Resize untuk faster processing
                face_roi_small = cv2.resize(face_roi, (192, 192))
                rgb_face = cv2.cvtColor(face_roi_small, cv2.COLOR_BGR2RGB)
                landmarks_result = face_mesh.process(rgb_face)
                
                if landmarks_result.multi_face_landmarks:
                    face_landmarks = landmarks_result.multi_face_landmarks[0]
                    current_embedding = get_face_embedding(face_landmarks.landmark)
                    
                    if len(known_face_embeddings) > 0:
                        distances = euclidean_distances(
                            [current_embedding],
                            known_face_embeddings
                        )[0]
                        
                        threshold = 45  # Lebih lenient untuk 7 foto
                        min_distance = np.min(distances)
                        min_index = np.argmin(distances)
                        
                        confidence = max(0, 1 - (min_distance / threshold))
                        
                        if min_distance < threshold and confidence > 0.4:  # 0.6 → 0.4
                            person_name = known_face_names[min_index]
                            
                            # Update current detection SAFELY
                            with detection_lock:
                                current_detection["name"] = person_name
                                current_detection["confidence"] = round(confidence, 2)
                                current_detection["timestamp"] = datetime.now().strftime("%H:%M:%S")
                            
                            # Print ONLY jika orang berubah (tanpa log)
                            last_recognized_name = person_name
                            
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
                                    "confidence": round(confidence, 2)
                                }
                                detection_history.append(history_msg)
                                if len(detection_history) > 50:
                                    detection_history.pop(0)
                                
                                # Save to Firebase
                                if firebase_initialized:
                                    save_face_detection(person_name, confidence)
                        else:
                            print(f"   ✗ No match (distance {min_distance:.2f} >= {threshold})")
                    else:
                        print(f"   ✗ No embeddings in dataset")
                else:
                    pass
                    
            except Exception as e:
                print(f"⚠️ Recognition error: {e}")
                import traceback
                traceback.print_exc()
        
        except Exception as e:
            print(f"❌ Recognition thread error: {e}")
            import time
            time.sleep(0.1)
    
    is_running = False


def video_thread():
    """Thread untuk processing video - TIDAK BLOCK untuk recognition"""
    global is_running, current_detection, detection_history, current_frame, recognition_queue
    
    frame_count = 0
    detection_frame_interval = 5
    recognition_send_interval = 30  # ~1 detik per recognition (30fps / 30 = 1 detik)
    
    # Keep track of last detected faces for continuous drawing
    last_box = []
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
            
            # FACE DETECTION - more frequent (every 5 frames)
            if frame_count % detection_frame_interval == 0:
                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_detection.process(rgb_frame)
                    
                    if results.detections:
                        detected_boxes = []
                        
                        # Process ALL detected faces
                        for detection in results.detections:
                            bbox = detection.location_data.relative_bounding_box
                            
                            x_min = max(0, int(bbox.xmin * w))
                            y_min = max(0, int(bbox.ymin * h))
                            x_max = min(w, int((bbox.xmin + bbox.width) * w))
                            y_max = min(h, int((bbox.ymin + bbox.height) * h))
                            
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
                    else:
                        last_box = []
                        
                except Exception as e:
                    print(f"⚠️ Face detection error: {e}")
            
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
                    
                    label = f"{person_name} ({confidence:.2f})"
                    cv2.putText(frame, label, (x_min, y_min - 10), 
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
        cap = cv2.VideoCapture(0)
        
        # Check if camera opened successfully
        if not cap.isOpened():
            is_running = False
            return jsonify({
                "status": "error", 
                "message": "Failed to open camera - check if it's being used by another app"
            })
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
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
        current_det = current_detection.copy()
    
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
    return jsonify({"history": detection_history})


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
    load_dataset()
    print('Localhost: http://localhost:5000 (Flask is about to start)')
    app.run(debug=False, host='localhost', port=5000, use_reloader=False)
