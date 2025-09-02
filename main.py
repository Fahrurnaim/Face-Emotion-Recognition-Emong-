import cv2
import torch
from ultralytics import YOLO
from model_definition import EfficientNetBiLSTM
from PIL import Image
import torchvision.transforms as transforms
import face_recognition
import os
import numpy as np

# === Device setup ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")

# === Load YOLO (untuk deteksi orang/wajah) ===
yolo_model = YOLO("yolov8n.pt")  # ganti dengan YOLO face model kalau ada

# === Load EfficientNet+BiLSTM (untuk klasifikasi emosi) ===
emo_model = EfficientNetBiLSTM()
emo_model.load_state_dict(torch.load("emotion_efficientnet_bilstm_trained.pth", map_location=device))
emo_model.to(device)
emo_model.eval()
print("[INFO] Emotion model loaded.")

# === Daftar label emosi ===
emotion_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# === Preprocessing untuk emosi ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# === Load dataset wajah untuk face recognition ===
known_encodings = []
known_names = []
dataset_dir = "faces"  # folder berisi subfolder nama orang

if os.path.exists(dataset_dir):
    for person_name in os.listdir(dataset_dir):
        person_dir = os.path.join(dataset_dir, person_name)
        if not os.path.isdir(person_dir):
            continue
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(img)
            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(person_name)
    print(f"[INFO] Loaded encodings for {len(known_names)} faces.")
else:
    print("[WARNING] Folder 'faces' tidak ditemukan. Semua wajah akan dianggap Unknown.")

# === Buka webcam ===
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Tidak bisa membuka webcam.")
    exit()

print("[INFO] Webcam started. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Step 1: YOLO deteksi orang (class 0 = person) ---
    results = yolo_model(frame, conf=0.5, classes=[0])

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # crop wajah
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            # --- Step 2a: Kenali identitas ---
            rgb_small = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_small)

            name = "Unknown"
            if len(encodings) > 0 and len(known_encodings) > 0:
                face_encoding = encodings[0]
                matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)

                if True in matches:
                    best_match_idx = np.argmin(face_distances)
                    name = known_names[best_match_idx]

            # --- Step 2b: Prediksi emosi ---
            try:
                face_tensor = transform(Image.fromarray(rgb_small)).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = emo_model(face_tensor)
                    pred_idx = torch.argmax(output, dim=1).item()
                    emotion = emotion_labels[pred_idx]
            except Exception as e:
                emotion = "N/A"
                print(f"[WARNING] Gagal prediksi emosi: {e}")

            # --- Step 3: Tampilkan hasil (nama + emosi) ---
            label = f"{name}: {emotion}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # === tampilkan real-time ===
    cv2.imshow("Face + Emotion Recognition", frame)

    # tekan q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
