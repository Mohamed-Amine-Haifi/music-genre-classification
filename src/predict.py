import os
import sys

import joblib
import pandas as pd

from features import extract_features

MODEL_PATH = "results/models/best_model.joblib"

# 1. Check that a file path was given
if len(sys.argv) != 2:
    sys.exit("Usage: python src/predict.py path/to/song.wav")

file_path = sys.argv[1]

# 2. Check that the files exist
if not os.path.isfile(file_path):
    sys.exit(f"Error: file not found: {file_path}")

if not os.path.isfile(MODEL_PATH):
    sys.exit("Error: model not found. Run python src/train.py first.")

# 3. Extract the features
try:
    row = extract_features(file_path)
except Exception as error:
    sys.exit(f"Error: could not read the audio file: {file_path} ({error!r})")

# 4. Build a table with one row
X = pd.DataFrame([row])

# 5. Load the model and predict
model = joblib.load(MODEL_PATH)
prediction = model.predict(X)

print(f"Predicted genre: {prediction[0]}")

# 6. Rank the genres and show the 3 best ones
scores = model.decision_function(X)[0]
order = scores.argsort()[::-1]
print("Top 3:", ", ".join(model.classes_[order[:3]]))