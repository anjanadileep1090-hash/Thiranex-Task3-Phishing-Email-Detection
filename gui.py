import os
import re
import pickle
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText
from scipy.sparse import hstack, csr_matrix
import numpy as np
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'model', 'phishing_model.pkl')


STOPWORDS = {
    'a','about','above','after','again','against','all','am','an','and','any','are','as','at','be','because','been','before','being','below','between','both','but','by','could','did','do','does','doing','down','during','each','few','for','from','further','had','has','have','having','he','her','here','hers','herself','him','himself','his','how','i','if','in','into','is','it','its','itself','just','me','more','most','my','myself','no','nor','not','now','of','off','on','once','only','or','other','our','ours','ourselves','out','over','own','same','she','should','so','some','such','than','that','the','their','theirs','them','themselves','then','there','these','they','this','those','through','to','too','under','until','up','very','was','we','were','what','when','where','which','while','who','whom','why','with','you','your','yours','yourself','yourselves'
}


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http[s]?://\S+|www\.\S+", ' ', text)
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


class PhishGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Phishing Email Detection Model')
        self.geometry('800x600')
        self.configure(bg='#0f1720')

        self.style = ttk.Style(self)
        self.style.theme_use('clam')

        self._load_model()
        self._build_ui()

    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror('Model not found', f'Model not found at {MODEL_PATH}. Run training first.')
            self.destroy()
            return
        with open(MODEL_PATH, 'rb') as f:
            bundle = pickle.load(f)
        self.model = bundle['model']
        self.vectorizer = bundle['vectorizer']
        self.keywords = bundle.get('keywords', ['click','verify','account','password','login','bank','urgent','update','security','confirm','refund'])

    def _build_ui(self):
        header = tk.Label(self, text='Phishing Email Detection Model', bg='#071029', fg='#8EE4AF', font=('Segoe UI', 18, 'bold'), pady=10)
        header.pack(fill='x')

        frame = tk.Frame(self, bg='#0f1720')
        frame.pack(fill='both', expand=True, padx=12, pady=12)

        lbl = tk.Label(frame, text='Email Text:', bg='#0f1720', fg='#E6EEF3', font=('Segoe UI', 11))
        lbl.pack(anchor='w')

        self.text_area = ScrolledText(frame, height=15, bg='#0b1220', fg='#E6EEF3', insertbackground='white', font=('Segoe UI', 10))
        self.text_area.pack(fill='both', expand=True, pady=(4,10))

        btn_frame = tk.Frame(frame, bg='#0f1720')
        btn_frame.pack(fill='x')

        check_btn = tk.Button(btn_frame, text='Check Email', bg='#0b96f3', fg='white', font=('Segoe UI', 10, 'bold'), command=self.check_email)
        check_btn.pack(side='left', padx=6, ipadx=10, ipady=6)

        clear_btn = tk.Button(btn_frame, text='Clear', bg='#2aa05a', fg='white', font=('Segoe UI', 10, 'bold'), command=self.clear_text)
        clear_btn.pack(side='left', padx=6, ipadx=10, ipady=6)

        exit_btn = tk.Button(btn_frame, text='Exit', bg='#d9534f', fg='white', font=('Segoe UI', 10, 'bold'), command=self.quit)
        exit_btn.pack(side='right', padx=6, ipadx=10, ipady=6)

        result_frame = tk.Frame(frame, bg='#071029', pady=10)
        result_frame.pack(fill='x', pady=(12,0))

        self.result_label = tk.Label(result_frame, text='Prediction: —', bg='#071029', fg='#E6EEF3', font=('Segoe UI', 14, 'bold'))
        self.result_label.pack(side='left', padx=8)

        self.risk_indicator = tk.Label(result_frame, text='', bg='#071029', fg='#E6EEF3', font=('Segoe UI', 14, 'bold'))
        self.risk_indicator.pack(side='right', padx=8)

        footer = tk.Label(self, text='Developed for Thiranex Internship Task 3', bg='#071029', fg='#9fb8c5', font=('Segoe UI', 9))
        footer.pack(fill='x', side='bottom')

    def clear_text(self):
        self.text_area.delete('1.0', tk.END)
        self.result_label.config(text='Prediction: —')
        self.risk_indicator.config(text='')

    def check_email(self):
        text = self.text_area.get('1.0', tk.END).strip()
        if not text:
            messagebox.showinfo('Input required', 'Please paste or type the email text.')
            return

        cleaned = preprocess_text(text)
        X_tfidf = self.vectorizer.transform([cleaned])
        url_c = np.log1p([count_urls(text)])
        kw_c = np.log1p([count_suspicious_keywords(text, self.keywords)])
        counts_sparse = csr_matrix(np.vstack([url_c, kw_c]).T)
        X = hstack([X_tfidf, counts_sparse])

        pred = self.model.predict(X)[0]
        if pred == 'phishing':
            self.result_label.config(text='🚨 PHISHING EMAIL DETECTED', fg='#ff6b6b')
            self.risk_indicator.config(text='High Risk', fg='#ff6b6b')
        else:
            self.result_label.config(text='✅ SAFE EMAIL', fg='#7ee787')
            self.risk_indicator.config(text='Low Risk', fg='#7ee787')


if __name__ == '__main__':
    app = PhishGUI()
    app.mainloop()
