import json
import numpy as np
import librosa
import tensorflow as tf

# ---------------- CONFIG ----------------
MODEL_PATH = "final_audio_model.h5"       # or best_audio_model.h5
ENCODER_PATH = "label_encoders.json"
AUDIO_FILE = "test_audio.wav"             # change this to your input file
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

# ---------------- HELPER FUNCTIONS ----------------
def preprocess_audio(path):
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)

    # Pad or trim to fixed duration
    target_len = int(SAMPLE_RATE * DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    # Convert to mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - MIN_DB) / (-MIN_DB)
    mel_norm = np.clip(mel_norm, 0.0, 1.0)

    # Expand for model input: (batch, n_mels, frames, 1)
    expected_frames = 1 + int((target_len - N_FFT) / HOP_LENGTH)
    mel_resized = tf.image.resize(np.expand_dims(mel_norm, -1), [N_MELS, expected_frames])
    mel_resized = np.expand_dims(mel_resized, axis=0)
    return mel_resized

# ---------------- PREDICT ----------------
mel_input = preprocess_audio(AUDIO_FILE)
species_pred, intent_pred = model.predict(mel_input)

species_idx = np.argmax(species_pred)
intent_idx = np.argmax(intent_pred)

print("\n🎧 Prediction Results:")
print(f"🕊️ Species: {species_classes[species_idx]} (Confidence: {species_pred[0][species_idx]:.2f})")
print(f"💬 Emotion/Intent: {intent_classes[intent_idx]} (Confidence: {intent_pred[0][intent_idx]:.2f})")
