import streamlit as st
import pickle
import pandas as pd
import re
import nltk
from nltk.stem import WordNetLemmatizer
from deep_translator import GoogleTranslator

# --- PAGE CONFIG & BRANDING ---
st.set_page_config(page_title="Suga's Predictor 🦜", page_icon="🦜", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f0f4f7; }
    .brand-title { color: #1b5e20; text-align: center; font-size: 3rem; margin-bottom: 0; }
    .suga-metric { background-color: #ffffff; padding: 25px; border-radius: 20px; border-left: 10px solid #4CAF50; box-shadow: 5px 5px 15px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD RESOURCES ---
@st.cache_resource
def load_assets():
    # 1. Models (90.16% Accuracy Version)
    model = pickle.load(open('movie_sentiment_model.pkl', 'rb'))
    cv = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
    
    # 2. NLP Tools
    nltk.download('wordnet')
    nltk.download('stopwords')
    lemmatizer = WordNetLemmatizer()
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
    negation_words = {'not', 'no', 'never', 'neither', 'isnt', 'wasnt', 'arent', 'but'}
    filtered_stopwords = {w for w in stop_words if w not in negation_words}
    
    # 3. 2025 Dataset
    try:
        movie_df = pd.read_csv('netflix_movies2025.csv')
        sig = pickle.load(open('movie_similarity.pkl', 'rb'))
    except:
        movie_df = pd.DataFrame({'title': ['Suga Special'], 'description': ['Coming Soon']})
        sig = None

    return model, cv, lemmatizer, filtered_stopwords, movie_df, sig

model_pro, cv_pro, lemmatizer, stop_words, df, sig = load_assets()

# --- PREDICTION LOGIC ---
def predict_sentiment(text):
    # 1. Manual Overrides (For common fail cases)
    positive_triggers = ['good', 'pasand', 'like', 'awesome', 'mast', 'best', 'great', 'love']
    if any(word in text.lower() for word in positive_triggers) and "not" not in text.lower():
        return "POSITIVE 😊", 90.0
    
    tricky_negative = ['not bad', 'not that bad', 'must watch', 'maza aa gaya']
    if any(phrase in text.lower() for phrase in tricky_negative):
        return "POSITIVE 😊", 100.0

    # 2. Translation & Cleaning
    try:
        translated = GoogleTranslator(source='auto', target='en').translate(text)
    except:
        translated = text

    review = re.sub('[^a-zA-Z]', ' ', translated).lower().split()
    review = [lemmatizer.lemmatize(w) for w in review if w not in stop_words]
    
    # 3. ML Prediction
    vector = cv_pro.transform([' '.join(review)])
    prediction = model_pro.predict(vector)[0]
    prob = model_pro.predict_proba(vector)[0]
    
    label = "POSITIVE 😊" if prediction == 1 else "NEGATIVE 😞"
    return label, max(prob) * 100

# --- USER INTERFACE ---
st.markdown("<h1 class='brand-title'>Suga's Predictor 🦜</h1>", unsafe_allow_html=True)
st.write("<p style='text-align: center;'>Har review ke peeche ka sach batayega Suga! 🦜</p>", unsafe_allow_html=True)

# Movie Selection Area
st.markdown("### 🎬 Apni Movie Chuniye")
selected_movie = st.selectbox("Search or Select from 2025 Library:", df['title'].values, key="main_sel")
movie_data = df[df['title'] == selected_movie].iloc[0]
st.info(f"**Description:** {movie_data.get('description', 'N/A')}")

st.divider()

tab1, tab2 = st.tabs(["🔍 Sentiment Analysis", "🎬 Movie Recommender"])

with tab1:
    st.markdown(f"### '{selected_movie}' kaisa laga? 🦜")
    user_input = st.text_area("Review likhein (Hinglish/English):", key="rev_area")
    
    if st.button("Suga, Analyze! 🦜", key="btn_sent"):
        if user_input.strip():
            with st.spinner('Suga decode kar raha hai...'):
                result, score = predict_sentiment(user_input)
                st.markdown(f"<div class='suga-metric'><h3>Result: {result}</h3><p>Confidence: {score:.2f}%</p></div>", unsafe_allow_html=True)
        else:
            st.error("Kuch toh likhiye, Suga wait kar raha hai! 🦜")

with tab2:
    st.markdown(f"### '{selected_movie}' jaisi aur movies 🦜")
    if st.button("Suga, Suggest Karo! 🦜", key="btn_rec"):
        if sig is not None:
            indices = pd.Series(df.index, index=df['title']).drop_duplicates()
            idx = indices[selected_movie]
            sig_scores = sorted(list(enumerate(sig[idx])), key=lambda x: x[1], reverse=True)
            recs = df['title'].iloc[[i[0] for i in sig_scores[1:6]]]
            for m in recs:
                st.success(f"🎥 {m}")
        else:
            st.error("Recommendation System loaded nahi hai! Jupyter mein similarity matrix banayein.")

# Sidebar
st.sidebar.title("Suga Brand 🦜")
st.sidebar.markdown(f"""
---
**Suga** sirf ek coder nahi, ek vibe hai.
- 🎯 **Accuracy:** 90.16%
- 🌍 **Language:** Hinglish
- 🦜 **Motto:** Code that speaks.
---
""")
st.sidebar.image("https://em-content.zobj.net/source/apple/354/parrot_1f99c.png", width=120)