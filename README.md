# Email Spam Filter

Detects spam and phishing emails using machine learning models (Naive Bayes, SVM, BERT) with hyperparameter tuning and phishing detection capabilities.

## Features

- **Multi-Model Approach**: Naive Bayes, SVM, and BERT classifiers
- **Hyperparameter Tuning**: GridSearch and RandomSearch optimization
- **Phishing Detection**: Advanced phishing email identification
- **Feature Engineering**: TF-IDF and text embeddings
- **Model Evaluation**: Comprehensive metrics and cross-validation
- **Threshold Optimization**: Tunable decision thresholds

## Tech Stack

- Python
- Naive Bayes (Scikit-learn)
- SVM (Scikit-learn)
- BERT (Transformers)
- TF-IDF (Scikit-learn)
- Pandas, NumPy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from spam_filter import SpamFilter

filter = SpamFilter(model='bert')
is_spam = filter.predict('email_text.txt')
print(f"Spam: {is_spam}")
```

## Project Structure

```
.
├── src/
│   ├── models/
│   ├── preprocessing/
│   ├── features/
│   └── evaluation/
├── data/
│   ├── train/
│   └── test/
├── tests/
├── requirements.txt
└── README.md
```

## License

MIT
