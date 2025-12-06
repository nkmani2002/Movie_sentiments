
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub('[^a-z\s]', ' ', text)
    words = [w for w in text.split() if w and w not in ENGLISH_STOP_WORDS]
    return " ".join(words)
