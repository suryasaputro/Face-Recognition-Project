"""
Face Recognition Training Script (OpenCV + Face Detection)
===========================================================

Script untuk training face recognition model.
Menggunakan OpenCV untuk face detection dan ekstraksi fitur.

Cara menjalankan:
$ python train_face_recognition.py
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
import logging

# Suppress warnings
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# Load pre-trained face detection cascade classifier
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Path
dataset_path = Path(__file__).parent / 'dataset'
model_dir = Path(__file__).parent / 'models'
model_dir.mkdir(exist_ok=True)

def extract_face_feature(face_roi):
    """Extract feature dari wajah menggunakan HOG (Histogram of Oriented Gradients)"""
    # Resize ke ukuran standard
    face_roi = cv2.resize(face_roi, (128, 128))
    
    # Convert to grayscale
    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    
    # Apply gamma correction untuk robust terhadap brightness ekstrim
    gamma = 1.2
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    gray = cv2.LUT(gray, table)
    
    # Apply CLAHE untuk robust terhadap pencahayaan
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Compute HOG features saja
    hog = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (16, 16), 9)
    hog_features = hog.compute(gray).flatten()
    
    return hog_features

def load_and_process_dataset():
    """Load dataset dan extract face embeddings"""
    embeddings = []
    labels = []
    person_info = {}
    
    if not dataset_path.exists():
        print("❌ Dataset folder not found!")
        return None, None, None
    
    print("📂 Loading and processing dataset...")
    print("="*60)
    
    for person_folder in sorted(dataset_path.iterdir()):
        if not person_folder.is_dir():
            continue
        
        person_name = person_folder.name
        photos = sorted(person_folder.glob('*.[jJ][pP]*'))
        
        if not photos:
            print(f"⚠️  {person_name}: No photos found")
            continue
        
        print(f"\n👤 Processing {person_name}...")
        successful_embeddings = 0
        
        for photo_path in photos:
            try:
                # Read image
                image = cv2.imread(str(photo_path))
                if image is None:
                    print(f"   ⚠️  {photo_path.name}: Cannot read image")
                    continue
                
                # Detect faces
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5, 
                    minSize=(30, 30)
                )
                
                if len(faces) == 0:
                    print(f"   ⚠️  {photo_path.name}: No face detected")
                    continue
                
                # Take the largest face
                largest_face = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = largest_face
                
                # Extract face ROI
                face_roi = image[y:y+h, x:x+w]
                
                # Extract feature
                feature = extract_face_feature(face_roi)
                
                embeddings.append(feature)
                labels.append(person_name)
                successful_embeddings += 1
                
                print(f"   ✅ {photo_path.name}: feature extracted (face size: {w}x{h})")
                
            except Exception as e:
                print(f"   ❌ {photo_path.name}: Error - {e}")
                continue
        
        if successful_embeddings > 0:
            person_info[person_name] = {
                'count': successful_embeddings,
                'total_photos': len(photos),
                'success_rate': f"{successful_embeddings/len(photos)*100:.1f}%"
            }
            print(f"   Summary: {successful_embeddings}/{len(photos)} features successfully extracted")
        else:
            print(f"   ❌ {person_name}: No valid features!")
    
    if not embeddings:
        print("\n❌ No valid embeddings found!")
        return None, None, None
    
    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels)
    
    print("\n" + "="*60)
    print(f"✅ Dataset processed successfully!")
    print(f"   Total embeddings: {len(embeddings)}")
    print(f"   Total persons: {len(set(labels))}")
    print(f"   Feature vector size: {embeddings.shape[1]}")
    print("="*60)
    
    return embeddings, labels, person_info

def train_model(embeddings, labels):
    """Create model dengan ALL original embeddings (bukan mean!)"""
    print("\n🎓 Creating model dengan ALL original embeddings...")
    print("="*60)
    
    # Simpan SEMUA embeddings, jangan di-mean
    known_embeddings_list = []
    known_labels_list = []
    unique_labels = sorted(np.unique(labels))
    person_counts = {}
    
    for idx, embedding in enumerate(embeddings):
        known_embeddings_list.append(embedding)
        known_labels_list.append(labels[idx])
        person_name = labels[idx]
        person_counts[person_name] = person_counts.get(person_name, 0) + 1
    
    for person_name in unique_labels:
        count = person_counts[person_name]
        print(f"   👤 {person_name}: {count} embeddings (ALL ORIGINAL)")
    
    model = {
        'known_embeddings': known_embeddings_list,  # LIST of all embeddings
        'known_labels': known_labels_list,  # Corresponding labels
        'known_names': list(unique_labels),
        'label_count': person_counts,
        'embedding_mean': np.mean(embeddings, axis=0),
        'embedding_std': np.std(embeddings, axis=0)
    }
    
    print("="*60)
    return model

def save_model(model, model_path):
    """Save model to file"""
    try:
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"\n💾 Model saved to: {model_path}")
        print(f"   File size: {model_path.stat().st_size / 1024:.2f} KB")
        return True
    except Exception as e:
        print(f"\n❌ Error saving model: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("FACE RECOGNITION TRAINING")
    print("="*60)
    
    # Load and process dataset
    embeddings, labels, person_info = load_and_process_dataset()
    if embeddings is None:
        print("\n❌ Training failed: No valid data")
        return False
    
    # Print detailed info
    print("\n📊 Dataset Information:")
    print("="*60)
    for person_name in sorted(person_info.keys()):
        info = person_info[person_name]
        print(f"   {person_name}:")
        print(f"      Extracted: {info['count']} embeddings")
        print(f"      From: {info['total_photos']} photos ({info['success_rate']})")
    print("="*60)
    
    # Train model
    model = train_model(embeddings, labels)
    
    # Save model
    model_path = model_dir / 'face_recognition_model.pkl'
    if save_model(model, model_path):
        print("\n✅ TRAINING COMPLETE!")
        print(f"\n📋 Model Statistics:")
        print(f"   File: {model_path}")
        print(f"   Size: {model_path.stat().st_size / 1024:.2f} KB")
        print(f"   Known persons: {len(model['known_names'])}")
        print(f"   Persons: {', '.join(sorted(model['known_names']))}")
        return True
    else:
        print("\n❌ TRAINING FAILED!")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
