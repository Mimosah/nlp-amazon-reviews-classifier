# NLP Amazon Reviews — Star Rating Classifier ⭐

> Natural language processing pipeline that classifies Amazon product reviews into star ratings using Word2Vec embeddings and machine learning classifiers.

---

## Overview

This project builds an NLP text classification system trained on Amazon product reviews. Starting from raw review text, it preprocesses and vectorizes the data using Word2Vec embeddings (via Gensim), then trains classifiers to predict the star rating (1–5) a reviewer gave to a product.

---

## Academic Context

| | |
|---|---|
| **Institution** | George Washington University |
| **Course** | Introduction to Machine Learning |
| **Term** | Fall 2025 |
| **Author** | Mimosa Chapananga |

---

## Dataset

**Source:** [Amazon Product Reviews — Stanford SNAP](https://snap.stanford.edu/data/amazon/productGraph/)

- Category used: **Digital Music Reviews**
- Dataset contains review text, star ratings, reviewer info, and helpfulness scores
- Only review text and star rating are used for modeling

| Feature | Description |
|---|---|
| `reviewText` | Raw review text written by the customer |
| `overall` | **Target** — star rating (1 to 5) |

---

## Methodology

### Text Preprocessing
- Lowercasing, tokenization, punctuation and special character removal
- Stopword removal using NLTK
- Prepared clean token sequences for Word2Vec training

### Feature Engineering — Word2Vec
- Trained Word2Vec embeddings on the review corpus using `gensim`
- Averaged word vectors per review to produce a fixed-size document embedding

### Modeling
- Trained classification models on document embeddings to predict star rating
- Evaluated both binary (positive/negative) and multi-class (1–5 stars) framing

### Evaluation
- Classification report (precision, recall, F1-score per class)
- Confusion matrix heatmap
- Accuracy score

---

## Key Findings

- Word2Vec embeddings captured meaningful semantic similarity between reviews
- Extreme ratings (1-star and 5-star) were easier to classify than mid-range ratings
- Review length and vocabulary richness correlated with rating predictability

---

## How to Run

```bash
git clone https://github.com/Mimosah/nlp-amazon-reviews-classifier.git
cd nlp-amazon-reviews-classifier
pip install -r requirements.txt
jupyter notebook notebooks/NLP_Amazon_Reviews_Star_Rating_Classifier.ipynb
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
gensim
nltk
jupyter
```

---

## Acknowledgements

Dataset sourced from [Stanford SNAP Amazon Product Reviews](https://snap.stanford.edu/data/amazon/productGraph/). Based on a tutorial by [Code Basics](https://github.com/codebasics/deep-learning-keras-tf-tutorial). Project completed as part of coursework at George Washington University.
