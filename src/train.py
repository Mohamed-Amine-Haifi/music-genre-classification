import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Load the features table and separate X (features) from y (genre)
df = pd.read_csv("dataset/features.csv")
X = df.drop(columns=["genre", "file_name"])
y = df["genre"]
print("X shape:", X.shape, "| y shape:", y.shape)

# 2. Split 80% train / 20% test, stratified by genre
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train size:", X_train.shape, "| Test size:", X_test.shape)

# 3. One pipeline per model: scale first, then classify
models = {
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5)),
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf")),
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
}

# 4. Compare the models with 5-fold cross-validation (train set only)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
print("\nCross-validation results:")
for name, pipeline in models.items():
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
    results[name] = scores
    print(f"{name}: mean = {scores.mean():.3f}, std = {scores.std():.3f}")

# 5. Pick the best model, fit it, and test it once
best_name = max(results, key=lambda name: results[name].mean())
best_model = models[best_name]
best_model.fit(X_train, y_train)
test_accuracy = best_model.score(X_test, y_test)
print(f"\nBest model: {best_name}")
print(f"Test accuracy of {best_name}: {test_accuracy:.3f}")

# 6. Save the trained pipeline
os.makedirs("results/models", exist_ok=True)
joblib.dump(best_model, "results/models/best_model.joblib")
print("Model saved in results/models/best_model.joblib")