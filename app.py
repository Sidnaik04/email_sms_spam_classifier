import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# ---------------------------
# 🔧 Setup
# ---------------------------
st.set_page_config(
    page_title="📧 Spam Classifier",
    page_icon="📩",
    layout="centered",
)

ps = PorterStemmer()


# ---------------------------
# 🧹 Text Preprocessing
# ---------------------------
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    # remove special characters
    y = [i for i in text if i.isalnum()]

    # remove stopwords and punctuation
    y = [
        i
        for i in y
        if i not in stopwords.words("english") and i not in string.punctuation
    ]

    # stemming
    y = [ps.stem(i) for i in y]

    return " ".join(y)


# ---------------------------
# 📦 Load Model and Vectorizer
# ---------------------------
try:
    tfidf = pickle.load(open("vectorizer.pkl", "rb"))
    model = pickle.load(open("model.pkl", "rb"))
except Exception as e:
    st.error("⚠️ Model or vectorizer file not found. Please check your files.")
    st.stop()

# ---------------------------
# 🧠 App Layout
# ---------------------------
st.markdown(
    "<h1 style='text-align:center;'>📩 Email/SMS Spam Classifier</h1>",
    unsafe_allow_html=True,
)
st.write(
    "Type or paste a message below and click **Predict** to see if it's Spam or Not Spam."
)

# Input box
input_sms = st.text_area(
    "✉️ Enter the message",
    placeholder="e.g. Congratulations! You've won a free vacation trip!",
)

# Predict button
if st.button("🚀 Predict"):
    if not input_sms.strip():
        st.warning("Please enter a message before predicting.")
    else:
        # 1. preprocess
        transformed_sms = transform_text(input_sms)

        # 2. vectorize
        vector_input = tfidf.transform([transformed_sms])

        # 3. predict
        result = model.predict(vector_input)[0]

        # 4. display
        st.markdown("---")
        if result == 1:
            st.markdown(
                """
                <div style="background-color:#ffcccc;padding:20px;border-radius:10px;text-align:center;">
                <h2 style="color:#b30000;">🚫 SPAM MESSAGE DETECTED!</h2>
                <p>This message appears to be unwanted or promotional content.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="background-color:#ccffcc;padding:20px;border-radius:10px;text-align:center;">
                <h2 style="color:#006600;">✅ This message is NOT Spam</h2>
                <p>Looks safe and legitimate.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.caption("Model: Multinomial Naive Bayes | Features: TF-IDF")

