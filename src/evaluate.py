import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# 1. Load the features table and separate X (features) from y (genre)
df = pd.read_csv("dataset/features.csv")
X = df.drop(columns=["genre", "file_name"])
y = df["genre"]
print("X shape:", X.shape, "| y shape:", y.shape)

# 2. Same split as in train.py (same values = same songs in the test set)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Test size:", X_test.shape)

# 3. Load the trained pipeline (scaler + SVM) saved by train.py
model = joblib.load("results/models/best_model.joblib")

# 4. Predict the genre of the 200 test songs
y_pred = model.predict(X_test)

# 5. Quick check: the accuracy must be the same as in train.py
accuracy = (y_pred == y_test).mean()
print(f"Test accuracy: {accuracy:.3f}")

# 6. Precision, recall and F1-score for each genre
report_text = classification_report(y_test, y_pred)
print(report_text)

# 7. Same report as a dictionary, then as a table (DataFrame)
report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()

# 8. Save the metrics in results/metrics/
os.makedirs("results/metrics", exist_ok=True)
report_df.to_csv("results/metrics/classification_report.csv")
with open("results/metrics/classification_report.txt", "w") as file:
    file.write(report_text)
print("Metrics saved in results/metrics/")

# 9. Confusion matrix: rows = true genre, columns = predicted genre
genres = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=genres)
print(cm)

# 10. Draw it and save it in results/figures/
os.makedirs("results/figures", exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 8))
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=genres)
display.plot(ax=ax, cmap="Blues", xticks_rotation=45)
ax.set_title("Confusion matrix - SVM on the test set")
plt.tight_layout()
plt.savefig("results/figures/confusion_matrix.png", dpi=150)
plt.close()
print("Confusion matrix saved in results/figures/confusion_matrix.png")