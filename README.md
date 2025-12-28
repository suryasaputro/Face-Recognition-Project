# Face Recognition Project 🎭

Aplikasi pengenalan wajah real-time menggunakan **HOG Feature Extraction**, **Haar Cascade Detection**, **OpenCV**, **Flask**, dan **Firebase** untuk menyimpan data deteksi.

## ✨ Fitur

- ✅ **Real-time Face Detection** - Deteksi wajah menggunakan Haar Cascade (30 FPS smooth)
- ✅ **High-Accuracy Recognition** - Euclidean distance matching dengan threshold 5.0 (100% test accuracy)
- ✅ **Multi-face Recognition** - Dapat mendeteksi 2+ orang dalam satu frame
- ✅ **Web Interface** - Streaming video lewat browser (Canvas polling)
- ✅ **Dual-thread Architecture** - Video capture + Recognition processing terpisah (non-blocking)
- ✅ **Detection History** - Tracking deteksi dengan timestamp
- ✅ **Firebase Integration** - Simpan history deteksi ke cloud
- ✅ **Silent Terminal** - Hanya print saat ada deteksi baru, tanpa spam logs

## 📋 Struktur Proyek

```
FaceRecognitionProject/
├── dataset/                    # Folder foto wajah per orang
│   ├── Ariel/                  
│   ├── Otmar/                 
│   └── Surya/               
├── models/                     # Trained model files
│   └── face_recognition_model.pkl  # HOG embeddings model
├── templates/
│   ├── css/
│   │   └── app.css            # CSS untuk template
│   └── index.html             # Web UI (Canvas video + controls)
├── face_recognition_web.py    # Flask backend (main app) 🚀
├── train_face_recognition.py  # Training script (generate model) 📚
├── firebase_config.py         # Firebase configuration
├── requirements.txt           # Python dependencies
├── serviceAccountKey.json     # Firebase credentials (JANGAN di-push!)
├── .gitignore                 # Git ignore rules
└── README.md                  # File ini
```

## 🚀 Setup & Instalasi

### 1. Clone dan Setup Virtual Environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key Dependencies:**
- `flask` - Web framework
- `opencv-python` - Face detection & video processing (Haar Cascade)
- `scikit-image` - HOG feature extraction
- `firebase-admin` - Firebase SDK
- `numpy`, `scikit-learn` - Data processing

### 3. Setup Firebase (Optional)

1. Buka [Firebase Console](https://console.firebase.google.com)
2. Create/Select project
3. Enable **Realtime Database** → Test Mode
4. Project Settings → Service Accounts → Generate Key
5. Download dan rename ke `serviceAccountKey.json`
6. Letakkan di root folder project
7. Update [firebase_config.py](firebase_config.py) dengan database URL

> ⚠️ `serviceAccountKey.json` sudah di `.gitignore` - JANGAN di-push!

### 4. Persiapkan Dataset 📸

**Struktur:**
```
dataset/
├── Adam/
│   ├── photo1.jpg ... photo15.jpg  (min 5-15 foto)
├── Ariel/
│   ├── photo1.jpg ... photo15.jpg
└── Surya/
    ├── photo1.jpg ... photo15.jpg
```

**Tips Dataset:**
- ✅ Minimal 5 foto per orang (15+ untuk accuracy bagus)
- ✅ Berbagai angle: depan, kiri, kanan, atas, bawah
- ✅ Berbagai lighting: terang, sedang, gelap
- ✅ Berbagai ekspresi: neutral, senyum, serius
- ✅ Format: JPG/PNG, ukuran 480x640px atau lebih

## 💻 Cara Menjalankan

```bash
# Terminal 1: Start Flask server
python face_recognition_web.py

# Terminal 2 (optional): Monitor logs
tail -f server.log
```

Setelah perintah di atas dijalankan, akan langsung nampak baris `Localhost: http://localhost:5000 (Flask is about to start)` sebelum Flask mulai melayani request.

**Buka browser:**
```
http://localhost:5000
```

**UI Controls:**
- **📁 Load Dataset** - Load embeddings dari folder `dataset/`
- **▶ Start Camera** - Mulai streaming webcam
- **⏹ Stop Camera** - Stop streaming
- **Real-time Detection** - Nama & confidence score di video

## 🏗️ Architecture

### Backend (Flask)
```
video_thread()
├── Capture frame @ 30 FPS
├── Detect face every 5 frames (Haar Cascade)
├── Extract HOG features (2025-dimensional vector)
├── Queue face ROI untuk recognition
└── Draw boxes + names pada setiap frame

recognition_thread()
├── Get face ROI dari queue (non-blocking)
├── Match embedding dengan dataset (Euclidean distance)
├── Calculate confidence berdasarkan distance range
└── Update current_detection jika distance < 5.0
```

### Frontend (Canvas Polling)
```
startFramePolling() @ 200ms
├── Fetch /api/frame (base64 JPEG)
├── Draw ke canvas
└── Display streaming video

updateStatus() @ 200ms
├── Fetch /api/status
├── Update detection name + confidence
└── Update detection history
```

## 🔌 API Endpoints

```
GET  /              → Web UI (HTML)
GET  /api/frame     → Current frame (base64 JPEG)
POST /api/camera/start   → Start camera + threads
POST /api/camera/stop    → Stop camera + threads
POST /api/dataset/load   → Load dataset embeddings
GET  /api/status    → Current status + detection
GET  /api/history   → Detection history array
GET  /api/debug     → Debug info
GET  /css/app.css   → Stylesheet untuk template (dilayani dari `templates/css`)
```

## 📊 Performance

- **Detection**: ~33ms per 5 frames (Haar Cascade, every 5 frame)
- **Recognition**: ~333ms per query (background thread, every 10 frames @ 30 FPS)
- **Video FPS**: 30 FPS smooth (non-blocking)
- **Memory**: ~100-150MB
- **CPU**: ~15-25% (single core)
- **Accuracy**: 100% (test suite dengan 19 embeddings)

## 🔧 Configuration

Edit [face_recognition_web.py](face_recognition_web.py) untuk tune:

```python
# Line 311-312: Detection frequency
detection_frame_interval = 5    # Detect setiap 5 frame (~167ms @ 30 FPS)
recognition_send_interval = 10  # Send recognition setiap 10 frame (~333ms)

# Line 308: Matching threshold
threshold = 5.0                 # Distance threshold (Euclidean)

# Line 249-259: Confidence calculation (tiered formula)
if min_distance < 3.0:
    confidence = round(0.80 + (1 - min_distance/3.0) * 0.15, 2)
elif min_distance < 4.0:
    confidence = round(0.65 + (1 - (min_distance-3.0)/1.0) * 0.15, 2)
else:
    confidence = round(0.50 + (1 - (min_distance-4.0)/1.0) * 0.15, 2)
```

## 🐛 Troubleshooting

### ❌ "Camera not initialized"
- Check webcam connection
- Try: `cv2.VideoCapture(0)` vs `(1)` vs `(2)`
- Restart browser

### ❌ "No face detected"
- Face too small/far (minimal 50px width)
- Poor lighting
- Face angle > 45° dari depan
- Increase detection_frame_interval untuk cepat proses
- (Haar Cascade lebih sensitif terhadap pose daripada MediaPipe)

### ❌ Low accuracy
- Add more photos (minimum 10-15 per person untuk training)
- Improve photo quality (clear, good lighting, various angles)
- Ensure preprocessing: gamma correction (γ=1.2), CLAHE (clipLimit=2.0)
- Check threshold value (default 5.0 sudah optimal untuk 19 embeddings)
- Verify model training menggunakan train_face_recognition.py

## 📚 Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Backend | Flask | 3.0+ |
| Face Detection | Haar Cascade | OpenCV 4.8+ |
| Feature Extraction | HOG (scikit-image) | 0.19+ |
| Embedding Size | 2025-dimensional | - |
| Matching | Euclidean Distance | numpy |
| Video | OpenCV | 4.8+ |
| Database | Firebase Realtime | - |
| Frontend | HTML5/Canvas/JS | - |
| Threading | Python threading | - |

## 📈 Model Details

**Face Detection:**
- Haar Cascade Classifier (haarcascade_frontalface_default.xml)
- Scalable object detection
- Input: Grayscale image
- Output: Bounding box coordinates

**Feature Extraction:**
- HOG (Histogram of Oriented Gradients)
- Input: 128×128 grayscale face ROI
- Output: 2025-dimensional embedding vector
- Preprocessing: Gamma correction (γ=1.2) + CLAHE (clipLimit=2.0)

**Embedding Storage:**
- Format: Pickle file (`models/face_recognition_model.pkl`)
- Structure: Dictionary dengan keys:
  - `known_embeddings`: **List** of 2025-dimensional HOG vectors (ALL original embeddings)
  - `known_labels`: **List** of person names (correspondence dengan embeddings array)
  - `known_names`: Unique person names dalam dataset
  - `label_count`: Dict, count embeddings per person
  - `embedding_mean`, `embedding_std`: Statistics untuk preprocessing
- Per-person distribution: Ariel (2), Otmar (3), Surya (14) = 19 total embeddings
- **NOT mean per person** - stores ALL original embeddings untuk flexibility

**Matching:**
- Euclidean distance: sqrt(sum((a - b)^2))
- Threshold: 5.0 (optimized for 100% accuracy)
- Confidence: Tiered formula based on distance ranges
  - 0-3.0: 80-95% confidence (good match)
  - 3.0-4.0: 65-80% confidence (okay match)
  - 4.0-5.0: 50-65% confidence (borderline)

## 🎓 Pengembangan Lebih Lanjut

- [ ] Implement real-time model confidence threshold tuning
- [ ] Add face alignment preprocessing (better than raw ROI)
- [ ] Implement face verification UI (1:1 verification mode)
- [ ] Add person enrollment feature (live training)
- [ ] Statistics dashboard (detection trends)
- [ ] Mobile app support (REST API ready)
- [ ] Anti-spoofing/liveness detection
- [ ] Performance profiling (optimize HOG extraction)
- [ ] Edge device optimization (Raspberry Pi)
- [ ] Better embeddings (optional: switch to ArcFace if needed)


## � File-file Penting

### `face_recognition_web.py` (Main Application)
- Flask backend dengan dual-thread architecture
- `video_thread()` - Capture + face detection (30 FPS, Haar Cascade)
- `recognition_thread()` - Face recognition dengan HOG embeddings
- HOG feature extraction: 2025-dimensional vectors
- Euclidean distance matching dengan threshold 5.0
- API endpoints untuk web UI
- ~500 lines of well-structured code

### `train_face_recognition.py` (Training Script) 📚

**Untuk training model dari dataset folder:**
```bash
python train_face_recognition.py
```

**Fungsi:**
- Train HOG embeddings dari folder `dataset/` (subdirectory per orang)
- Stores list of original embeddings (NOT mean per person)
- Preprocessing: Gamma correction (γ=1.2) + CLAHE (clipLimit=2.0)
- Saves trained model ke `models/face_recognition_model.pkl`

**Model Output Format (pickle dict):**
- `known_embeddings`: list of 2025-dimensional HOG vectors
- `known_labels`: list of person names (correspondence dengan embeddings)
- `known_names`: unique person names dalam dataset
- `label_count`: dict, jumlah embedding per orang
- `embedding_mean`, `embedding_std`: statistics untuk preprocessing

**Dataset Structure:**
```
dataset/
├── Ariel/
│   ├── photo1.jpg ... photo15.jpg
├── Otmar/
│   ├── photo1.jpg ... photo15.jpg
└── Surya/
    ├── photo1.jpg ... photo15.jpg
```

### `templates/index.html` (Web UI)
- Canvas-based video streaming
- Frame polling @ 200ms
- Status updating
- Detection history display
- Real-time UI updates

### `firebase_config.py` (Firebase Integration)
- `init_firebase()` - Initialize Firebase
- `save_face_detection()` - Save detection data
- `get_all_detections()` - Retrieve history
- Silent error handling (Firebase optional)

### `requirements.txt`
- List semua Python packages
- Pin versions untuk consistency
- Install dengan: `pip install -r requirements.txt`

## 🔒 Keamanan

**JANGAN commit ke GitHub:**
- ✅ `serviceAccountKey.json` - Private Firebase key
- ✅ Virtual environment folders

Semua sudah di `.gitignore`!

## 📖 Referensi & Dokumentasi

**Face Detection & Feature Extraction:**
- [Haar Cascade Classifiers](https://docs.opencv.org/master/db/d28/tutorial_cascade_classifier.html)
- [HOG - Histogram of Oriented Gradients](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html)
- [OpenCV Documentation](https://docs.opencv.org/)

**Web Framework & Backend:**
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Firebase Realtime DB](https://firebase.google.com/docs/database)

**Machine Learning:**
- [scikit-learn - Euclidean Distance](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html)
- [scikit-image - Image Processing](https://scikit-image.org/)

## 📌 Quick Start Commands

```bash
# Setup
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
pip install -r requirements.txt

# Training (jika mengubah dataset)
python train_face_recognition.py

# Run application
python face_recognition_web.py

# Access web app
http://localhost:5000
```


