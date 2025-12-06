
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import pickle
from utils import clean_text
import os

def main(csv_path='data/sample_reviews.csv', model_out='models/model.pkl', vec_out='models/tfidf.pkl'):
    df = pd.read_csv(csv_path)
    df['clean'] = df['review'].astype(str).apply(clean_text)
    X = df['clean']
    y = df['sentiment'].map({'positive':1, 'negative':0})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    X_train_t = vec.fit_transform(X_train)
    X_test_t = vec.transform(X_test)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_t, y_train)
    preds = model.predict(X_test_t)
    print('Accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    os.makedirs('models', exist_ok=True)
    with open(model_out, 'wb') as f:
        pickle.dump(model, f)
    with open(vec_out, 'wb') as f:
        pickle.dump(vec, f)

if __name__ == '__main__':
    main()
