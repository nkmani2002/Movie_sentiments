
import streamlit as st
import pickle
from utils import clean_text
import os

st.set_page_config(page_title='Movie Review Sentiment Analyzer', layout='centered')

st.title('🎬 Movie Review Sentiment Analyzer')
st.write('Enter a movie review and the app predicts whether the sentiment is positive or negative.')

MODEL_PATH = 'models/model.pkl'
VEC_PATH = 'models/tfidf.pkl'

if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
    st.warning('Model files not found. Run `python train_model.py` locally to train and create models. A small sample model is included in this package.')
else:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VEC_PATH, 'rb') as f:
        vec = pickle.load(f)

    review = st.text_area('Enter review text', height=150)
    if st.button('Predict Sentiment'):
        if not review.strip():
            st.error('Please enter a review.')
        else:
            clean = clean_text(review)
            X = vec.transform([clean])
            pred = model.predict(X)[0]
            proba = model.predict_proba(X)[0]
            label = 'Positive' if pred==1 else 'Negative'
            confidence = max(proba)
            st.subheader(f'Sentiment: {label} (confidence: {confidence:.2f})')
            if pred==1:
                st.success('This review is predicted as Positive.')
            else:
                st.error('This review is predicted as Negative.')
