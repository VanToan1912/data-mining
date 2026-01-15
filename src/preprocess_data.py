import os
import cv2
import shutil
import numpy as np
from sklearn.model_selection import train_test_split

# =========================
# CONFIG
# =========================
RAW_DATASET_DIR = "data/Fer-2013/train"
OUTPUT_DIR = "data/processed"

IMG_SIZE = 48
VAL_SPLIT = 0.2
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# =========================
# CREATE OUTPUT FOLDERS
# =========================
for split in ["train", "val"]:
    for emotion in EMOTIONS:
        os.makedirs(os.path.join(OUTPUT_DIR, split, emotion), exist_ok=True)

# =========================
# PROCESS EACH EMOTION
# =========================
for emotion in EMOTIONS:
    emotion_dir = os.path.join(RAW_DATASET_DIR, emotion)
    images = os.listdir(emotion_dir)

    images = [img for img in images if img.lower().endswith(('.png', '.jpg', '.jpeg'))]

    train_imgs, val_imgs = train_test_split(
        images,
        test_size=VAL_SPLIT,
        random_state=42
    )

    print(f"[INFO] {emotion}: {len(train_imgs)} train, {len(val_imgs)} val")

    # ---- TRAIN ----
    for img_name in train_imgs:
        img_path = os.path.join(emotion_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

        save_path = os.path.join(
            OUTPUT_DIR, "train", emotion, img_name
        )
        cv2.imwrite(save_path, resized)

    # ---- VALIDATION ----
    for img_name in val_imgs:
        img_path = os.path.join(emotion_dir, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

        save_path = os.path.join(
            OUTPUT_DIR, "val", emotion, img_name
        )
        cv2.imwrite(save_path, resized)

print("[DONE] FER-2013 preprocessing completed!")
