"""
Feature Engineering for Reddit Drama Prediction.

Extracts features from AITA (Am I The Asshole) Reddit posts to predict
whether the community will judge the poster negatively (YTA/ESH verdicts).
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from typing import Dict


class DramaFeatureExtractor:
    """Extract features for drama prediction from AITA posts."""

    # Drama-triggering keywords common in controversial AITA posts
    DRAMA_KEYWORDS = [
        'divorce', 'cheating', 'affair', 'breakup', 'toxic', 'abuse', 'manipulation',
        'gaslighting', 'narcissist', 'entitled', 'disrespect', 'betrayal', 'liar',
        'sue', 'lawsuit', 'police', 'illegal', 'theft', 'stolen', 'racist', 'sexist',
        'discrimination', 'harassment', 'assault', 'violence', 'threat', 'danger',
        'fired', 'unemployed', 'debt', 'eviction', 'homeless',
        'custody', 'pregnant', 'wedding', 'inheritance', 'money', 'rent',
        'roommate', 'landlord', 'boss', 'coworker', 'neighbor'
    ]

    # Profanity patterns
    PROFANITY_PATTERNS = [
        r'\bf+u+c+k+', r'\bs+h+i+t+', r'\bd+a+m+n+', r'\bh+e+l+l+',
        r'\ba+s+s+h+o+l+e+', r'\bb+i+t+c+h+', r'\bc+r+a+p+'
    ]

    def __init__(self):
        """Initialize sentiment analyzers."""
        self.vader = SentimentIntensityAnalyzer()

    def extract_text_features(self, text: str) -> Dict:
        """Extract basic text features from a string."""
        if pd.isna(text) or not text:
            return {
                'text_length': 0,
                'word_count': 0,
                'avg_word_length': 0,
                'sentence_count': 0,
                'question_marks': 0,
                'exclamation_marks': 0,
                'caps_ratio': 0,
                'profanity_count': 0,
            }

        words = text.split()
        sentences = text.split('.')

        return {
            'text_length': len(text),
            'word_count': len(words),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'sentence_count': len(sentences),
            'question_marks': text.count('?'),
            'exclamation_marks': text.count('!'),
            'caps_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
            'profanity_count': sum(
                len(re.findall(pattern, text.lower()))
                for pattern in self.PROFANITY_PATTERNS
            ),
        }

    def extract_sentiment_features(self, text: str) -> Dict:
        """Extract sentiment features using VADER and TextBlob."""
        if pd.isna(text) or not text:
            return {
                'vader_negative': 0,
                'vader_neutral': 0,
                'vader_positive': 0,
                'vader_compound': 0,
                'textblob_polarity': 0,
                'textblob_subjectivity': 0,
            }

        # VADER sentiment
        vader_scores = self.vader.polarity_scores(text)

        # TextBlob sentiment
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
        except:
            polarity = 0
            subjectivity = 0

        return {
            'vader_negative': vader_scores['neg'],
            'vader_neutral': vader_scores['neu'],
            'vader_positive': vader_scores['pos'],
            'vader_compound': vader_scores['compound'],
            'textblob_polarity': polarity,
            'textblob_subjectivity': subjectivity,
        }

    def extract_drama_keywords(self, text: str) -> Dict:
        """Count drama-related keywords in text."""
        if pd.isna(text) or not text:
            return {'drama_keyword_count': 0, 'drama_keyword_ratio': 0}

        text_lower = text.lower()
        words = text_lower.split()

        keyword_count = sum(1 for keyword in self.DRAMA_KEYWORDS if keyword in text_lower)
        keyword_ratio = keyword_count / len(words) if words else 0

        return {
            'drama_keyword_count': keyword_count,
            'drama_keyword_ratio': keyword_ratio,
        }

    def extract_comment_sentiment(self, comment1: str, comment2: str) -> Dict:
        """Extract sentiment from top comments."""
        sentiments = []
        for comment in [comment1, comment2]:
            if pd.notna(comment) and comment:
                score = self.vader.polarity_scores(str(comment))['compound']
                sentiments.append(score)

        if sentiments:
            return {
                'comment_sentiment_mean': np.mean(sentiments),
                'comment_sentiment_std': np.std(sentiments) if len(sentiments) > 1 else 0,
            }
        return {
            'comment_sentiment_mean': 0,
            'comment_sentiment_std': 0,
        }

    def engineer_features(self, posts_df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete feature engineering pipeline for AITA data.

        Args:
            posts_df: DataFrame with AITA posts (columns: id, title, text, verdict, comment1, comment2, score)

        Returns:
            DataFrame with all engineered features
        """
        print("Starting feature engineering...")
        df = posts_df.copy()

        # Combine title and text
        df['full_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')

        # Extract text features
        print("  Extracting text features...")
        text_features = df['full_text'].apply(self.extract_text_features)
        text_features_df = pd.DataFrame(text_features.tolist())

        # Extract sentiment features
        print("  Extracting sentiment features...")
        sentiment_features = df['full_text'].apply(self.extract_sentiment_features)
        sentiment_features_df = pd.DataFrame(sentiment_features.tolist())

        # Extract drama keywords
        print("  Extracting drama keywords...")
        drama_features = df['full_text'].apply(self.extract_drama_keywords)
        drama_features_df = pd.DataFrame(drama_features.tolist())

        # Extract comment sentiment
        print("  Analyzing comment sentiment...")
        comment_features = df.apply(
            lambda row: self.extract_comment_sentiment(row.get('comment1', ''), row.get('comment2', '')),
            axis=1
        )
        comment_features_df = pd.DataFrame(comment_features.tolist())

        # Combine all features
        result_df = pd.concat([
            df,
            text_features_df,
            sentiment_features_df,
            drama_features_df,
            comment_features_df
        ], axis=1)

        # Create target variable: YTA and ESH = drama (1), NTA and NAH = not drama (0)
        print("  Creating target variable...")
        result_df['verdict_clean'] = result_df['verdict'].str.lower().str.strip()
        result_df['is_drama'] = result_df['verdict_clean'].isin(['yta', 'esh']).astype(int)

        # Normalize score for use as feature
        if 'score' in result_df.columns:
            result_df['score_normalized'] = (result_df['score'] - result_df['score'].mean()) / (result_df['score'].std() + 1)

        print(f"Feature engineering complete. Shape: {result_df.shape}")
        print(f"Drama posts (YTA/ESH): {result_df['is_drama'].sum()} ({result_df['is_drama'].mean()*100:.1f}%)")
        print(f"Non-drama posts (NTA/NAH): {(~result_df['is_drama'].astype(bool)).sum()} ({(~result_df['is_drama'].astype(bool)).mean()*100:.1f}%)")

        return result_df
