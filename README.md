# music-genre-classification

Music genre classification using audio spectrograms and Machine Learning algorithms.

## Project Description

This project classifies music tracks by genre. Each audio file is turned into numerical features, most of them computed from a spectrogram (STFT or mel spectrogram). Classical Machine Learning models then learn to predict the genre from these features.

Pipeline: Audio → Spectrogram → Feature extraction → Machine Learning → Predicted genre.

## Objectives

- Explore the GTZAN audio data (waveforms and mel spectrograms).
- Extract numerical features from the audio.
- Train and compare KNN, SVM and Random Forest.
- Keep the best model and evaluate it on unseen songs (metrics and confusion matrix).
- Predict the genre of a new audio file.

## Technologies

- Python
- Librosa (audio loading, spectrograms, feature extraction)
- NumPy, Pandas, SciPy
- Scikit-learn (Pipeline, StandardScaler, KNN, SVM, Random Forest, metrics)
- Matplotlib, Seaborn
- Joblib (saving the model)
- Jupyter Notebook

Only classical Machine Learning is used. No Deep Learning, CNN, TensorFlow or PyTorch.

## Dataset

[GTZAN Music Genre Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification): 1,000 audio files of about 30 seconds, 100 per genre.

One file is corrupted (`jazz/jazz.00054.wav`, a known GTZAN issue) and is skipped, so the working dataset has **999 songs** (99 jazz, 100 for each other genre).

The audio is not tracked by Git. Download it and place it in `dataset/genres_original/`.

## Music Genres

Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock.

## Features

`src/features.py` extracts 44 features per song (audio loaded at 22,050 Hz):

- 13 MFCC means + 13 MFCC standard deviations
- 12 chroma means
- Spectral centroid, bandwidth and rolloff (means)
- RMS energy (mean), computed from an STFT spectrogram
- Tempo (a rough estimate, it can be half or double the real value)
- Zero-crossing rate (mean), computed from the waveform, not from a spectrogram

## Predict from the microphone

```powershell
python src/predict_mic.py
```

Start a song near the PC, then press Enter. The script records 30 seconds, saves it in `dataset/mic_recording.wav` and prints the predicted genre and a top 3. The scores are not probabilities. When two or more genres have the same number of votes, the predicted genre can differ from the first one in the top 3.

A small test with a phone speaker (one run per song):

| Song | Real genre | Predicted |
|---|---|---|
| Vivaldi, "Spring" | classical | classical |
| Michael Jackson, "Billie Jean" | pop | disco |
| Metallica, "Enter Sandman" | metal | rock |

The model was trained on GTZAN files, so noise, the phone speaker and the PC microphone can reduce accuracy.

## Project structure

```
.
├── src/
│   ├── features.py     # Feature extraction -> dataset/features.csv
│   ├── train.py        # Model comparison and training
│   ├── evaluate.py     # Test metrics and confusion matrix
│   └── predict.py      # Genre prediction for one audio file
├── notebooks/
│   └── 01_exploration.ipynb
├── results/
│   ├── figures/        # Plots (spectrograms, confusion matrix)
│   ├── metrics/        # Evaluation results (classification report)
│   └── models/         # Trained models (not tracked)
├── dataset/            # Audio data and features.csv (not tracked, create locally)
└── requirements.txt    # Python dependencies
```

## Setup (Windows PowerShell)

```powershell
git clone <repository-url>
cd music-genre-classification
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source venv/bin/activate`.

## Usage

Run all commands from the project root, with the virtual environment active.

1. Extract the features (creates `dataset/features.csv`):

```powershell
python src/features.py
```

2. Train and compare the models (prints the scores and saves the best model in `results/models/best_model.joblib`):

```powershell
python src/train.py
```

3. Evaluate the best model on the test set (saves the metrics in `results/metrics/` and the confusion matrix in `results/figures/`):

```powershell
python src/evaluate.py
```

4. Predict the genre of an audio file (run `src/train.py` first, so the model exists):

```powershell
python src/predict.py path/to/song.wav
```

Put the path in quotes if it contains spaces. The script prints the predicted genre and a top 3 ranking. The model only knows the 10 GTZAN genres and can be wrong. It was trained on 30-second clips, so results on full songs may be less reliable.

To explore the data, run `jupyter notebook`.

## Method

- The data is split 80% train / 20% test, stratified by genre (`random_state=42`).
- KNN, SVM (RBF kernel) and Random Forest are compared with 5-fold stratified cross-validation on the train set only.
- Each model is a Pipeline (`StandardScaler` + model), so the scaling is fitted only on the training part of each fold, which avoids data leakage.
- The best model is fitted on the full train set and tested once on the test set.
- `src/evaluate.py` reuses the same split, so the 200 test songs are never seen during training. It computes precision, recall and F1-score per genre and draws the confusion matrix.

## Results

### Model comparison

| Model | CV accuracy (mean ± std) |
|---|---|
| KNN (k=5) | 0.658 ± 0.049 |
| SVM (RBF) | **0.736 ± 0.042** |
| Random Forest (100 trees) | 0.666 ± 0.047 |

Best model: **SVM**, with **0.705 accuracy on the test set** (200 unseen songs). Random guessing would give 0.10. All models use default parameters, with no tuning yet.

### Evaluation on the test set

Per-genre scores of the SVM on the 200 unseen songs (20 per genre):

| Genre | Precision | Recall | F1-score |
|---|---|---|---|
| blues | 0.59 | 0.65 | 0.62 |
| classical | 1.00 | 0.95 | 0.97 |
| country | 0.62 | 0.65 | 0.63 |
| disco | 0.48 | 0.50 | 0.49 |
| hiphop | 0.57 | 0.60 | 0.59 |
| jazz | 0.73 | 0.95 | 0.83 |
| metal | 0.88 | 0.70 | 0.78 |
| pop | 0.81 | 0.85 | 0.83 |
| reggae | 0.70 | 0.70 | 0.70 |
| rock | 0.77 | 0.50 | 0.61 |
| **macro avg** | **0.71** | **0.70** | **0.70** |

Overall accuracy: **0.705**.

![Confusion matrix](results/figures/confusion_matrix.png)

Main observations:

- Classical is almost perfect (F1 0.97).
- Disco and hiphop are the hardest genres. 5 disco songs are predicted as hiphop and 5 hiphop songs as disco.
- Rock has the lowest recall (0.50), and its errors are spread over many genres.
- Jazz has a high recall (0.95) but a lower precision (0.73): some songs from other genres are wrongly predicted as jazz.
- With only 20 test songs per genre, small differences between genres are not reliable.

The full report is in `results/metrics/`.

## Project Status

In Progress

- [x] Project setup
- [x] Data exploration
- [x] Feature extraction
- [x] Model training and comparison
- [x] Detailed evaluation (confusion matrix, per-genre scores)
- [x] Prediction on a new audio file

## Author

Amine Haifi

## License

MIT, see [LICENSE](LICENSE).