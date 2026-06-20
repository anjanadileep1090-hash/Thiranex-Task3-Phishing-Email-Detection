# Phishing Email Detection Model

## Project Overview

Phishing Email Detection Model is a Python application that uses machine learning to classify emails as phishing or safe. It demonstrates text preprocessing, feature extraction (TF-IDF, URL and suspicious keyword counts), model training with Scikit-learn, and a professional Tkinter GUI for real-time prediction.

## Features

- Text preprocessing: lowercase, punctuation removal, stopword removal, tokenization
- Feature extraction: TF-IDF, URL detection count, suspicious keyword count
- Trains Multinomial Naive Bayes and Logistic Regression models
- Evaluation metrics: Accuracy, Precision, Recall, F1 Score, Confusion Matrix
- Visualizations: Accuracy comparison, Confusion matrix heatmap
- Dark-themed Tkinter GUI with risk indicator and clear/exit controls

## Dataset Information

The sample dataset is provided in `dataset/emails.csv` with two columns: `text` and `label` (values: `phishing`, `safe`). This repository includes a small sample dataset for demonstration. For production, replace `dataset/emails.csv` with a larger labeled dataset.

## Technologies Used

- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- nltk
- Tkinter (GUI)

## Installation Steps

1. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the training script to train models and save the best model:

```bash
python train_model.py
```

This will create `model/phishing_model.pkl` and save visualization images in `screenshots/`.

## How to Run the GUI

After training (or if `model/phishing_model.pkl` is present), run:

```bash
python gui.py
```

Paste or type an email into the text area and click `Check Email` to see the prediction.

## Sample Results

- `screenshots/accuracy_comparison.png` — Accuracy comparison chart between models
- `screenshots/confusion_matrix.png` — Confusion matrix heatmap for the selected best model

## Repository

GitHub repository: <https://github.com/yourusername/Phishing-Email-Detection>

## Notes

- The included dataset is small and for demonstration only. Use a larger, labeled dataset for production quality.
- The training script will download necessary NLTK resources if not already available.

---

Developed for Thiranex Internship Task 3
