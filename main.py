from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import librosa
import json
import os
import uuid

# ---------------- CONFIG ----------------
MODEL_PATH = "ModelFile/final_audio_model.h5"
ENCODER_PATH = "ModelFile/label_encoders.json"
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

SAMPLE_RATE = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
DURATION = 3.0
MIN_DB = -80.0

# ---------------- LOAD MODEL & ENCODERS ----------------
model = tf.keras.models.load_model(MODEL_PATH)
with open(ENCODER_PATH, "r") as f:
    encoders = json.load(f)
species_classes = encoders["species_classes"]
intent_classes = encoders["intent_classes"]

# ---------------- FASTAPI APP ----------------
app = FastAPI()

# CORS setup for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can replace "*" with your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- HELPER FUNCTION ----------------
def preprocess_audio(file_path):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)

    # Pad or trim
    target_len = int(SAMPLE_RATE * DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - MIN_DB) / (-MIN_DB)
    mel_norm = np.clip(mel_norm, 0.0, 1.0)

    expected_frames = 1 + int((target_len - N_FFT) / HOP_LENGTH)
    mel_resized = tf.image.resize(np.expand_dims(mel_norm, -1), [N_MELS, expected_frames])
    mel_resized = np.expand_dims(mel_resized, axis=0)
    return mel_resized

@app.get("/")
async def root():
    return {"message": "Welcome to the Audio Prediction API"}

# ---------------- API ENDPOINT ----------------
@app.post("/audio_predict/")
async def predict_audio(file: UploadFile = File(...)):
    try:
        # Save uploaded file temporarily
        file_id = str(uuid.uuid4())
        file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Preprocess and predict
        mel_input = preprocess_audio(file_path)
        species_pred, intent_pred = model.predict(mel_input)

        # Get class names
        species_idx = int(np.argmax(species_pred))
        intent_idx = int(np.argmax(intent_pred))
        response = {
            "species": species_classes[species_idx],
            "species_confidence": float(species_pred[0][species_idx]),
            "emotion": intent_classes[intent_idx],
            "emotion_confidence": float(intent_pred[0][intent_idx])
        }

        os.remove(file_path)
        return response

    except Exception as e:
        return {"error": str(e)}
