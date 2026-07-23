# 🛡️ SMS Spam Classifier

This is a Machine Learning web application built with Streamlit that classifies SMS messages as either **Spam** (malicious/unsolicited) or **Ham** (legitimate).

## Overview

The model uses a Natural Language Processing (NLP) pipeline to clean and analyze text. It processes the input by removing stopwords, applying lemmatization, and converting the text into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency). A Multinomial Naive Bayes algorithm then predicts the classification.

## Features

* **Interactive UI:** Built using Streamlit for an easy-to-use web interface.
* **Real-time Classification:** Instantly predicts if a custom message is Spam or Ham.
* **NLP Preprocessing:** Utilizes NLTK for robust text cleaning and tokenization.

## Project Structure

* `app.py`: The main Streamlit web application script.
* `model.pkl`: The trained Multinomial Naive Bayes model.
* `vectorizer.pkl`: The fitted TF-IDF vectorizer.
* `requirements.txt`: The list of Python dependencies required to run the app.
* `Spam_SMS.csv`: The dataset used for training (optional to include).

## How to Run Locally

1. Clone this repository to your local machine.
2. Install the required dependencies using pip:
   ```bash
   pip install -r requirements.txt
