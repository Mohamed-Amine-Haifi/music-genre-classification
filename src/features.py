import librosa
import numpy as np
import os 
import warnings
import pandas as pd


def extract_features(file_path):
    signal, sample_rate = librosa.load(file_path)

    mfcc = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=signal, sr=sample_rate)
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sample_rate)
    bandwidth = librosa.feature.spectral_bandwidth(y=signal, sr=sample_rate)
    rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sample_rate)
    zcr = librosa.feature.zero_crossing_rate(signal)
    spectrogram = np.abs(librosa.stft(signal))
    rms = librosa.feature.rms(S=spectrogram)
    tempo = librosa.feature.tempo(y=signal, sr=sample_rate)

    row = {}

    for i in range(13):
        row[f"mfcc{i + 1}_mean"] = np.mean(mfcc[i])
        row[f"mfcc{i + 1}_std"] = np.std(mfcc[i])

    for i in range(12):
        row[f"chroma{i + 1}_mean"] = np.mean(chroma[i])

    row["centroid_mean"] = np.mean(centroid)
    row["bandwidth_mean"] = np.mean(bandwidth)
    row["rolloff_mean"] = np.mean(rolloff)
    row["zcr_mean"] = np.mean(zcr)
    row["rms_mean"] = np.mean(rms)
    row["tempo"] = tempo[0]

    return row


if __name__ == "__main__":
    dataset_folder = "dataset/genres_original"
    all_rows = []

    for genre in sorted(os.listdir(dataset_folder)):
        genre_folder = os.path.join(dataset_folder, genre)

        for file_name in sorted(os.listdir(genre_folder)):
            file_path = os.path.join(genre_folder, file_name)

            try:
                row = extract_features(file_path)
            except Exception as error:
                warnings.warn(f"Skipped {file_path}: {error}")
                continue

            row["genre"] = genre
            row["file_name"] = file_name
            all_rows.append(row)

        print("Done:", genre, "-", len(all_rows), "files so far")

    df = pd.DataFrame(all_rows)
    df.to_csv("dataset/features.csv", index=False)

    print("Shape:", df.shape)
    print("Missing values:", df.isna().sum().sum())

    df = pd.read_csv("dataset/features.csv")
    print(df["genre"].value_counts())
    print(df[["mfcc1_mean", "tempo", "zcr_mean"]].describe())