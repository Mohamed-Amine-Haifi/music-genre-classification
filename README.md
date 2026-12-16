# music-genre-classification

Music genre classification using audio features and Machine Learning algorithms.

## Project structure

```
.
├── src/                # Source code
├── notebooks/          # Jupyter notebooks
├── results/
│   ├── figures/        # Plots
│   ├── metrics/        # Evaluation results
│   └── models/         # Trained models (not tracked)
├── dataset/            # Audio data (not tracked, create locally)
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

```powershell
jupyter notebook
```

## License

MIT, see [LICENSE](LICENSE).