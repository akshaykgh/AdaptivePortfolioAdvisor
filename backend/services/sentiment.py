# backend/services/sentiment.py
from transformers import pipeline

sentiment_model = pipeline(
    "text-classification",
    model="ProsusAI/finbert"
)

def get_sentiment_score(text):
    result = sentiment_model(text)[0]
    print(result)
    label = result['label']
    score = result['score']

    if label == "positive":
        return score
    elif label == "negative":
        return -score
    else:
        return 0

def get_average_sentiment(text_list):
    scores = []

    for text in text_list:
        scores.append(get_sentiment_score(text))

    if len(scores) == 0:
        return 0

    return sum(scores) / len(scores)