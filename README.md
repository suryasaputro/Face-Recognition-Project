# Face Recognition Project 🎭

Aplikasi pengenalan wajah real-time menggunakan **DeepFace**, **OpenCV**, dan **Firebase** untuk menyimpan data deteksi.

## 📋 Struktur Proyek

```
Face Recognition Project/
├── dataset/              # Folder foto wajah per orang (jangan di-push)
│   ├── Adam/            # Berisi foto-foto wajah Adam
│   ├── Ariel/           # Berisi foto-foto wajah Ariel
│   └── Surya/           # Berisi foto-foto wajah Surya
├── deepface_main.py     # Kode utama aplikasi
├── firebase_config.py   # Konfigurasi Firebase
├── requirements.txt     # Dependencies Python
├── serviceAccountKey.json (RAHASIA - jangan di-push)
├── .gitignore           # File/folder yang dikecualikan dari Git
└── README.md            # File ini
```

## 🚀 Setup & Instalasi

### 1. Buat Virtual Environment Python

**Windows (Command Prompt):**
```bash
python -m venv venv
venv\Scripts\activate
```

**Windows (PowerShell):**
```bash
python -m venv venv
venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies yang diinstall:**
- `deepface` - Deep learning untuk pengenalan wajah
- `opencv-python` - Computer vision dan webcam
- `firebase-admin` - SDK Firebase untuk Python
- `numpy`, `pandas` - Data processing

### 3. Setup Firebase ⚙️

**Langkah-langkah:**

1. Buka [Firebase Console](https://console.firebase.google.com)
2. Buat project baru atau gunakan yang sudah ada
3. Di sidebar, pilih **Realtime Database**
   - Klik **Create Database**
   - Pilih lokasi server (default: us-central1)
   - Mulai dalam mode **Test Mode** (untuk development)
4. Di **Project Settings** → **Service Accounts**
   - Pilih **Python**
   - Klik **Generate Key**
   - File JSON akan ter-download
5. Rename file tersebut menjadi `serviceAccountKey.json`
6. Pindahkan ke **root folder project** (sebelah deepface_main.py)
7. Update `firebase_config.py`:
   - Cari baris: `'databaseURL': 'https://YOUR_PROJECT_ID.firebaseio.com'`
   - Ganti `YOUR_PROJECT_ID` dengan ID project Firebase Anda

> ⚠️ **PENTING:** `serviceAccountKey.json` adalah file rahasia! Sudah ada di `.gitignore`, pastikan JANGAN di-push ke GitHub!

### 4. Persiapkan Dataset 📸

**Struktur Dataset:**
```
dataset/
├── Adam/
│   ├── adam_1.jpg
│   ├── adam_2.jpg
│   ├── adam_3.jpg
│   └── ... (minimal 5-10 foto)
├── Ariel/
│   ├── ariel_1.jpg
│   ├── ariel_2.jpg
│   └── ...
└── Surya/
    ├── surya_1.jpg
    ├── surya_2.jpg
    └── ...
```

**Tips Pengumpulan Dataset:**
- Minimal 5-10 foto per orang (lebih banyak = lebih akurat)
- Ambil dari berbagai sudut wajah (depan, samping kiri/kanan)
- Variasikan pencahayaan (terang, sedang, gelap)
- Format: JPG atau PNG
- Ukuran optimal: 480x640 pixel atau lebih

## 💻 Cara Menjalankan

**Pastikan virtual environment sudah aktif!**

```bash
python deepface_main.py
```

**Kontrol Program:**
- **'q'** - Keluar dari program
- **'s'** - Capture screenshot (disimpan sebagai `screenshot_X.jpg`)
- **Arahkan wajah ke kamera** - Aplikasi akan otomatis mengenali

## 📊 Output & Log

Ketika wajah terdeteksi, aplikasi akan:
1. ✅ Menampilkan nama dan confidence score di layar
2. ✅ Print informasi deteksi ke console
3. ✅ Menyimpan ke Firebase (jika terkoneksi dan confidence > 0.5)

**Contoh Output Console:**
```
[INFO] Memuat dataset...
  ✓ Adam: 8 foto
  ✓ Ariel: 6 foto
  ✓ Surya: 7 foto
[SUCCESS] Dataset loaded: 3 orang
[SUCCESS] Webcam berhasil dibuka
[DETECTED] Adam (0.9234)
[SUCCESS] Data deteksi Adam tersimpan di Firebase
```

## 🔧 Troubleshooting

### ❌ "serviceAccountKey.json tidak ditemukan"
- Pastikan file sudah ada di root project
- Cek nama file (case-sensitive pada Linux/Mac)

### ❌ "Gagal membuka webcam"
- Cek koneksi kamera/webcam
- Pastikan aplikasi lain tidak menggunakan kamera
- Restart aplikasi

### ❌ "Wajah tidak terdeteksi"
- Pastikan pencahayaan cukup terang
- Arahkan wajah langsung ke kamera
- Jarak optimal: 30-100 cm dari kamera
- Kualitas foto dataset harus bagus

### ❌ "Firebase Connection Error"
- Cek internet connection
- Verifikasi `databaseURL` sudah benar
- Pastikan `serviceAccountKey.json` valid
- Cek rules di Firebase Realtime Database (Test Mode harus enabled)

### ❌ DeepFace sangat lambat
- Model Facenet hanya diunduh di run pertama (besar ~170 MB)
- Proses recognition dioptimalkan setiap 5 frame
- Tunggu proses download model selesai

## 📁 File-file Penting

### `deepface_main.py`
- Main application
- Load dataset → Inisialisasi kamera → Real-time recognition
- Fitur: Face detection, verification, Firebase integration

### `firebase_config.py`
- Fungsi `init_firebase()` - Initialize Firebase
- Fungsi `save_face_detection()` - Simpan deteksi ke database
- Fungsi `get_all_detections()` - Ambil semua deteksi

### `requirements.txt`
- List semua Python packages yang dibutuhkan
- Update dengan `pip install -r requirements.txt`

### `.gitignore`
- Exclude file sensitif dari Git:
  - `serviceAccountKey.json` ✅
  - `dataset/` ✅
  - `venv/` ✅
  - `__pycache__/` ✅

## 🔒 Keamanan

**JANGAN pernah commit ke GitHub:**
- ✅ `serviceAccountKey.json` - Sudah di .gitignore
- ✅ `dataset/` - Dataset pribadi, sudah di .gitignore
- ✅ `.env` files - Credentials, sudah di .gitignore

**Untuk menghapus file yang sudah di-commit:**
```bash
git rm --cached serviceAccountKey.json
git commit -m "Remove sensitive file"
```

## 📈 Model yang Digunakan

- **Facenet** - Deep learning model untuk face embeddings
- **Haar Cascade** - Real-time face detection
- **Cosine Distance** - Similarity measurement

## 🎓 Pengembangan Lebih Lanjut

Fitur yang bisa ditambahkan:
- [ ] Face recognition dari foto file (bukan hanya webcam)
- [ ] Statistik deteksi per orang
- [ ] Notifikasi ketika wajah terdeteksi
- [ ] UI dengan web interface (Flask/Streamlit)
- [ ] Database local SQLite sebagai backup Firebase
- [ ] Email notification untuk deteksi tertentu
- [ ] Face enrollment otomatis
- [ ] Real-time streaming ke cloud

## 📚 Referensi

- [DeepFace Documentation](https://github.com/serengalp/deepface)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Firebase Realtime Database](https://firebase.google.com/docs/database)
- [Python Virtual Environment](https://docs.python.org/3/tutorial/venv.html)

## 👨‍💻 Author

Face Recognition Project - Universitas Tidar

## 📄 License

MIT License - Free to use and modify

---

**Pertanyaan?** Check console output atau jalankan debug mode dengan menambah print statements di code!
