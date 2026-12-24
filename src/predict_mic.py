import os
import sys

import joblib
import numpy as np
import pandas as pd
import sounddevice as sd
from scipy.io import wavfile

from features import extract_features

SAMPLE_RATE = 22050   # same rate as the features
DURATION = 30         # seconds, like the GTZAN clips
WAV_PATH = "dataset/mic_recording.wav"
MODEL_PATH = "results/models/best_model.joblib"

# 1. Load the model first, so a missing model fails before recording
model = joblib.load(MODEL_PATH)

# 2. Record from the microphone
input("Start the song on your phone, then press Enter...")
print(f"Recording for {DURATION} seconds...")
try:
    recording = sd.rec(DURATION * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
except Exception as error:
    sys.exit(f"Microphone error: {error}\nCheck the Windows microphone settings.")

# 3. Stop if the recording is almost silent
if np.max(np.abs(recording)) < 0.01:
    sys.exit("The recording is almost silent. Check the microphone and the volume.")

# 4. Save the recording as a WAV file
os.makedirs("dataset", exist_ok=True)
wavfile.write(WAV_PATH, SAMPLE_RATE, recording)
print("Recording saved in", WAV_PATH)

# 5. Extract the features (a table with one row)
X = pd.DataFrame([extract_features(WAV_PATH)])

# 6. Predict the genre
print("\nPredicted genre:", model.predict(X)[0])

# 7. Top 3 genres (higher score = preferred by the SVM)
scores = model.decision_function(X)[0]
top3 = np.argsort(scores)[::-1][:3]
print("Top 3:")
for i in top3:
    print(f"  {model.classes_[i]} (score {scores[i]:.2f})")