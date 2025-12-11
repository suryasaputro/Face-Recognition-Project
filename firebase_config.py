"""
Firebase Configuration Module
Mengelola inisialisasi Firebase untuk database dan penyimpanan data wajah terdeteksi
"""

import firebase_admin
from firebase_admin import credentials
from firebase_admin import db
from firebase_admin import storage
import os
from datetime import datetime


def init_firebase():
    """
    Inisialisasi Firebase dengan service account key
    
    Requirements:
    - serviceAccountKey.json harus ada di root project
    - URL database Firebase harus dikonfigurasi di serviceAccountKey.json
    
    Returns:
        bool: True jika berhasil, False jika sudah diinisialisasi atau error
    """
    try:
        # Cek apakah Firebase sudah diinisialisasi
        if firebase_admin._apps:
            return True
        
        # Path ke service account key
        service_account_path = os.path.join(
            os.path.dirname(__file__), 
            'serviceAccountKey.json'
        )
        
        # Validasi file existence
        if not os.path.exists(service_account_path):
            return False
        
        # Load credentials
        cred = credentials.Certificate(service_account_path)
        
        # Initialize Firebase dengan database URL
        firebase_admin.initialize_app(cred, {
            'databaseURL': 'https://face-recognition-project-794a5-default-rtdb.firebaseio.com'
        })
        print("[INFO] Firebase connected ✓")
        return True
        
    except Exception as e:
        print(f"[ERROR] Gagal menginisialisasi Firebase: {str(e)}")
        return False


def save_face_detection(person_name, confidence_score, image_path=None):
    """
    Simpan data deteksi wajah ke Firebase Realtime Database
    
    Args:
        person_name (str): Nama orang yang terdeteksi
        confidence_score (float): Score akurasi pengenalan (0-1)
        image_path (str, optional): Path ke gambar terdeteksi
    
    Returns:
        bool: True jika berhasil disimpan
    """
    try:
        ref = db.reference('face_detections')
        
        # Format data dengan timestamp
        detection_data = {
            'person_name': person_name,
            'confidence': round(confidence_score, 4),
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path or 'none'
        }
        
        # Push ke database
        ref.push(detection_data)
        # Successfully saved (silent)
        return True
        
    except Exception as e:
        # Silent fail - Firebase optional
        return False


def get_all_detections():
    """
    Ambil semua data deteksi wajah dari Firebase
    
    Returns:
        list: Daftar deteksi wajah atau empty list jika error
    """
    try:
        ref = db.reference('face_detections')
        data = ref.get()
        
        if data:
            return list(data.values()) if isinstance(data, dict) else data
        return []
        
    except Exception as e:
        print(f"[WARNING] Gagal mengambil data: {str(e)}")
        return []


if __name__ == '__main__':
    # Test inisialisasi Firebase
    init_firebase()
    print("[INFO] Modul firebase_config.py siap digunakan")
