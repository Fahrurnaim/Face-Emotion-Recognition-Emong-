import face_recognition
import cv2
import os
import pickle

# Folder tempat menyimpan dataset wajah
DATASET_DIR = "faces"
ENCODINGS_PATH = "encodings.pkl"

known_encodings = []
known_names = []

# Loop semua subfolder (tiap orang)
for person_name in os.listdir(DATASET_DIR):
    person_folder = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_folder):
        continue

    print(f"[INFO] Processing {person_name}...")

    # Loop semua foto dalam folder orang tsb
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        image = cv2.imread(img_path)

        if image is None:
            print(f"[WARNING] Gagal membaca {img_path}")
            continue

        # Convert ke RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Cari wajah
        boxes = face_recognition.face_locations(rgb, model="hog")  # bisa "cnn" kalau GPU
        encodings = face_recognition.face_encodings(rgb, boxes)

        for encoding in encodings:
            known_encodings.append(encoding)
            known_names.append(person_name)

# Simpan hasil encoding
print(f"[INFO] Menyimpan {len(known_encodings)} wajah ke {ENCODINGS_PATH}")
data = {"encodings": known_encodings, "names": known_names}

with open(ENCODINGS_PATH, "wb") as f:
    pickle.dump(data, f)
