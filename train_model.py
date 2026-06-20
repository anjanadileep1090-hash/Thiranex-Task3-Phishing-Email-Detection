import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

import nltk

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_ROOT, 'dataset', 'emails.csv')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'model', 'phishing_model.pkl')
SCREENSHOT_DIR = os.path.join(PROJECT_ROOT, 'screenshots')

os.makedirs(os.path.join(PROJECT_ROOT, 'model'), exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


STOPWORDS = {
    'a','about','above','after','again','against','all','am','an','and','any','are','as','at','be','because','been','before','being','below','between','both','but','by','could','did','do','does','doing','down','during','each','few','for','from','further','had','has','have','having','he','her','here','hers','herself','him','himself','his','how','i','if','in','into','is','it','its','itself','just','me','more','most','my','myself','no','nor','not','now','of','off','on','once','only','or','other','our','ours','ourselves','out','over','own','same','she','should','so','some','such','than','that','the','their','theirs','them','themselves','then','there','these','they','this','those','through','to','too','under','until','up','very','was','we','were','what','when','where','which','while','who','whom','why','with','you','your','yours','yourself','yourselves'
}


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http[s]?://\S+|www\.\S+", ' ', text)
    # keep only letters and spaces
    text = re.sub(r"[^a-z\s]", ' ', text)
    tokens = re.findall(r"\b[a-z]+\b", text)
    tokens = [t for t in tokens if t not in STOPWORDS]
    return ' '.join(tokens)


def count_urls(text):
    return len(re.findall(r'http[s]?://|www\.', text))


def count_suspicious_keywords(text, keywords):
    text_l = text.lower()
    count = 0
    for kw in keywords:
        count += text_l.count(kw)
    return count


def load_dataset(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=['text', 'label'])
    return df


def build_features(df, vectorizer=None, fit_vectorizer=True, keywords=None):
    texts_raw = df['text'].astype(str).tolist()
    texts_clean = [preprocess_text(t) for t in texts_raw]

    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=3000)
        X_tfidf = vectorizer.fit_transform(texts_clean)
    else:
        X_tfidf = vectorizer.transform(texts_clean)

    url_counts = np.array([count_urls(t) for t in texts_raw])
    if keywords is None:
        keywords = ['click', 'verify', 'account', 'password', 'login', 'bank', 'urgent', 'update', 'security', 'confirm', 'refund']
    keyword_counts = np.array([count_suspicious_keywords(t, keywords) for t in texts_raw])

    counts = np.vstack([np.log1p(url_counts), np.log1p(keyword_counts)]).T
    counts_sparse = csr_matrix(counts)

    X = hstack([X_tfidf, counts_sparse])
    return X, vectorizer, keywords


def evaluate_model(model, X_test, y_test, label_map=None):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label='phishing')
    rec = recall_score(y_test, y_pred, pos_label='phishing')
    f1 = f1_score(y_test, y_pred, pos_label='phishing')
    cm = confusion_matrix(y_test, y_pred, labels=['phishing', 'safe'])
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'confusion_matrix': cm, 'y_pred': y_pred}


def plot_accuracy_comparison(scores, outpath):
    names = list(scores.keys())
    accs = [scores[n]['accuracy'] for n in names]
    plt.figure(figsize=(6,4))
    sns.barplot(x=names, y=accs, palette=['#1f77b4','#2ca02c'])
    plt.ylim(0,1)
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_confusion_matrix(cm, labels, outpath):
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def main():
    df = load_dataset(DATA_PATH)

    X_all, vectorizer, keywords = build_features(df)
    y_all = df['label'].astype(str)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(X_all, y_all, df.index, test_size=0.25, random_state=42, stratify=y_all)

    models = {
        'MultinomialNB': MultinomialNB(),
        'LogisticRegression': LogisticRegression(max_iter=1000)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        res = evaluate_model(model, X_test, y_test)
        results[name] = res
        print(f"=== {name} ===")
        print(classification_report(y_test, res['y_pred']))

    # Choose best model by F1
    best_name = max(results.keys(), key=lambda n: results[n]['f1'])
    best_model = models[best_name]
    print(f"Best model: {best_name} (F1={results[best_name]['f1']:.3f})")

    # Save model bundle
    bundle = {'model': best_model, 'vectorizer': vectorizer, 'keywords': keywords}
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(bundle, f)

    # Plots
    plot_accuracy_comparison(results, os.path.join(SCREENSHOT_DIR, 'accuracy_comparison.png'))
    cm = results[best_name]['confusion_matrix']
    plot_confusion_matrix(cm, ['phishing','safe'], os.path.join(SCREENSHOT_DIR, 'confusion_matrix.png'))

    # Print summary
    for name, res in results.items():
        print(f"{name} -> Accuracy: {res['accuracy']:.3f}, Precision: {res['precision']:.3f}, Recall: {res['recall']:.3f}, F1: {res['f1']:.3f}")


if __name__ == '__main__':
    main()
