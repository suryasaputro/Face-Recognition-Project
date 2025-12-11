# Face Recognition Project 🎭

Aplikasi pengenalan wajah real-time menggunakan **MediaPipe**, **OpenCV**, **Flask**, dan **Firebase** untuk menyimpan data deteksi.

## ✨ Fitur

- ✅ **Real-time Face Detection** - Deteksi wajah menggunakan MediaPipe (30 FPS smooth)
- ✅ **Multi-face Recognition** - Dapat mendeteksi 2+ orang dalam satu frame
- ✅ **Web Interface** - Streaming video lewat browser (Canvas polling)
- ✅ **Dual-thread Architecture** - Video capture + Recognition processing terpisah (non-blocking)
- ✅ **Detection History** - Tracking deteksi dengan timestamp
- ✅ **Firebase Integration** - Simpan history deteksi ke cloud
- ✅ **Silent Terminal** - Hanya print saat ada deteksi, tanpa spam logs

## 📋 Struktur Proyek

```
FaceRecognitionProject/
├── dataset/              # Folder foto wajah per orang
│   ├── Adam/            # Foto-foto wajah Adam (min 5-15 foto)
│   ├── Ariel/           # Foto-foto wajah Ariel (min 5-15 foto)
│   └── Surya/           # Foto-foto wajah Surya (min 5-15 foto)
├── templates/
│   ├── css/            # CSS untuk template (dilayani oleh `/css/app.css`)
│   └── index.html       # Web UI (Canvas video + controls)
├── face_recognition_web.py    # Flask backend (main app)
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
- `mediapipe` - Face detection & landmarks
- `opencv-python` - Video processing
- `firebase-admin` - Firebase SDK
- `numpy`, `scikit-learn` - Data processing
- `protobuf==4.23.4` - Memperbaiki `MessageFactory` yang dipakai MediaPipe agar server bisa booting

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
├── Detect face every 5 frames (MediaPipe FaceDetection)
├── Queue face ROI setiap 30 frame
└── Draw boxes + names pada setiap frame

recognition_thread()
├── Get face ROI dari queue (non-blocking)
├── Extract landmarks (MediaPipe FaceMesh 468 points)
├── Generate embedding (1404-dimensional vector)
├── Match dengan dataset embeddings (Euclidean distance)
└── Update current_detection jika confidence > 0.6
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

- **Detection**: ~30ms per frame (MediaPipe optimized)
- **Recognition**: ~500ms per face (background thread)
- **Video FPS**: 30 FPS smooth (non-blocking)
- **Memory**: ~200-300MB
- **CPU**: ~20-30% (single core)

## 🔧 Configuration

Edit [face_recognition_web.py](face_recognition_web.py) untuk tune:

```python
# Line 216-217: Recognition frequency
recognition_send_interval = 30  # Setiap 30 frame (~1 detik @ 30 FPS)

# Line 163: Matching thresholds
threshold = 60              # Distance threshold
confidence > 0.6            # Min confidence untuk match
```

## 🐛 Troubleshooting

### ❌ "Camera not initialized"
- Check webcam connection
- Try: `cv2.VideoCapture(0)` vs `(1)` vs `(2)`
- Restart browser

### ❌ "No landmarks detected"
- Face too small/far
- Poor lighting
- Face angle > 60° dari depan

### ❌ Firebase offline
- Check internet connection
- Verify database URL di firebase_config.py
- Enable Test Mode di Firebase Console

### ❌ Low accuracy
- Add more photos (minimum 10-15 per person)
- Improve photo quality (clear, good lighting)
- Vary angles dan lighting conditions

## 📚 Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Backend | Flask | 3.0+ |
| Face Detection | MediaPipe | 0.10.21 |
| Face Landmarks | MediaPipe FaceMesh | 468 points |
| Embedding | Custom (468*3 dim) | - |
| Matching | Euclidean Distance | sklearn |
| Video | OpenCV | 4.8+ |
| Database | Firebase Realtime | - |
| Frontend | HTML5/Canvas/JS | - |
| Threading | Python threading | - |

## 📈 Model Details

**Face Detection:**
- MediaPipe FaceDetection (lightweight variant)
- Input: RGB image
- Output: Bounding box + confidence

**Face Landmarks:**
- MediaPipe FaceMesh
- 468 3D facial landmarks
- Converts to 1404-dimensional embedding vector

**Matching:**
- Euclidean distance: sqrt(sum((a - b)^2))
- Threshold-based classification
- Confidence = max(0, 1 - distance/threshold)

## 🎓 Pengembangan Lebih Lanjut

- [ ] Use better embeddings (FaceNet, ArcFace)
- [ ] Add face alignment preprocessing
- [ ] Implement face verification UI
- [ ] Add person enrollment feature
- [ ] Statistics dashboard
- [ ] Mobile app support
- [ ] Edge device optimization (Raspberry Pi)
- [ ] Liveness detection


## � File-file Penting

### `face_recognition_web.py` (Main Application)
- Flask backend dengan dual-thread architecture
- `video_thread()` - Capture + face detection (30 FPS)
- `recognition_thread()` - Face recognition (background)
- API endpoints untuk web UI
- ~475 lines of well-structured code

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

### `.gitignore`
```
serviceAccountKey.json  # Firebase credentials
dataset/               # Training data (optional)
.venv/                # Virtual environment
__pycache__/          # Python cache
*.pyc                 # Compiled Python
.DS_Store             # macOS files
```

## 🔒 Keamanan

**JANGAN commit ke GitHub:**
- ✅ `serviceAccountKey.json` - Private Firebase key
- ✅ Virtual environment folders

Semua sudah di `.gitignore`!

## 📖 Referensi

- [MediaPipe Face Detection](https://google.github.io/mediapipe/solutions/face_detection.html)
- [MediaPipe Face Mesh](https://google.github.io/mediapipe/solutions/face_mesh.html)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Firebase Realtime DB](https://firebase.google.com/docs/database)
- [OpenCV Documentation](https://docs.opencv.org/)


