import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Set professional page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="🛡️",
    layout="centered"
)

# Download required NLTK resources silently
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

# Initialize NLP tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Load the saved model and vectorizer
@st.cache_resource
def load_models():
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('spam_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

tfidf, mnb = load_models()

# Exact preprocessing function from your notebook
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(words)

# UI Design starts here
st.title("🛡️ SMS Spam Classifier")
st.markdown("Enter a text message below to determine whether it is **Spam** or **Ham** (legitimate).")

# Input area
user_input = st.text_area("Message to analyze:", height=150, placeholder="e.g., Congratulations! You've won a $1000 gift card...")

# Action button
if st.button("Analyze Message", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a message to analyze.")
    else:
        with st.spinner('Analyzing text...'):
            # 1. Preprocess
            cleaned_text = preprocess_text(user_input)
            
            # 2. Vectorize
            vectorized_text = tfidf.transform([cleaned_text]).toarray()
            
            # 3. Predict
            prediction = mnb.predict(vectorized_text)[0]
            
            # 4. Display professional results
            st.markdown("### Result")
            if prediction == 1:
                st.error("🚨 **SPAM DETECTED**")
                st.markdown("This message exhibits patterns commonly found in unsolicited or malicious spam.")
            else:
                st.success("✅ **HAM (SAFE)**")
                st.markdown("This message appears to be a legitimate, standard communication.")

# Sidebar for extra context
with st.sidebar:
    st.header("About the Model")
    st.write("This application uses a Machine Learning pipeline to classify messages.")
    st.write("**Model:** Multinomial Naive Bayes")
    st.write("**Features:** TF-IDF with Unigrams and Bigrams")
    st.write("**NLP Processing:** Lemmatization & Stopword Removal")