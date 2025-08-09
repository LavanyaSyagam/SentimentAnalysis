import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')


def analyze_sentiment(text):

    sia = SentimentIntensityAnalyzer()
    
    sentiment_scores = sia.polarity_scores(text)
    
   
    if sentiment_scores['compound'] >= 0.05:
        sentiment = 'Positive'
    elif sentiment_scores['compound'] <= -0.05:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
    
    return sentiment, sentiment_scores

if __name__ == "__main__":
    
    df = pd.read_csv(r'C:\Users\LENOVO L14\Downloads\IMDB Dataset.csv')
    
    
    df['Predicted Sentiment'], df['Scores'] = zip(*df['review'].apply(analyze_sentiment))
    
    
    print(df[['review', 'sentiment', 'Predicted Sentiment', 'Scores']])