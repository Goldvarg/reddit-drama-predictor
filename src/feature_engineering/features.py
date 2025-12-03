"""
Feature Engineering for Reddit Drama Prediction.

This module extracts features from Reddit posts and comments including:
- Sentiment analysis (VADER, TextBlob)
- Comment velocity and patterns
- Text statistics
- Engagement metrics
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from typing import List, Dict
from datetime import datetime


class DramaFeatureExtractor:
    """Extract features for drama prediction from Reddit posts and comments."""

    # Drama-triggering keywords (based on common controversial topics)
    DRAMA_KEYWORDS = [
        'divorce', 'cheating', 'affair', 'breakup', 'toxic', 'abuse', 'manipulation',
        'gaslighting', 'narcissist', 'entitled', 'disrespect', 'betrayal', 'liar',
        'sue', 'lawsuit', 'police', 'illegal', 'theft', 'stolen', 'racist', 'sexist',
        'discrimination', 'harassment', 'assault', 'violence', 'threat', 'danger',
        'emergency', 'crisis', 'fired', 'unemployed', 'debt', 'eviction', 'homeless',
        'custody', 'child', 'pregnant', 'abortion', 'religion', 'politics', 'trump',
        'vaccine', 'covid', 'mask', 'gun', 'immigration', 'lgbtq', 'trans', 'gender'
    ]

    # Profanity indicators (simplified for demonstration)
    PROFANITY_PATTERNS = [
        r'\bf+u+c+k+', r'\bs+h+i+t+', r'\bd+a+m+n+', r'\bh+e+l+l+',
        r'\ba+s+s+h+o+l+e+', r'\bb+i+t+c+h+', r'\bc+r+a+p+'
    ]

    def __init__(self):
        """Initialize sentiment analyzers."""
        self.vader = SentimentIntensityAnalyzer()

    def extract_text_features(self, text: str) -> Dict:
        """
        Extract basic text features from a string.

        Args:
            text: Input text

        Returns:
            Dictionary of text features
        """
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
        """
        Extract sentiment features using VADER and TextBlob.

        Args:
            text: Input text

        Returns:
            Dictionary of sentiment features
        """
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
        """
        Count drama-related keywords in text.

        Args:
            text: Input text

        Returns:
            Dictionary with drama keyword counts
        """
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

    def extract_post_features(self, posts_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract all features from posts DataFrame.

        Args:
            posts_df: DataFrame with Reddit posts

        Returns:
            DataFrame with extracted features
        """
        df = posts_df.copy()

        # Combine title and selftext
        df['full_text'] = df['title'].fillna('') + ' ' + df['selftext'].fillna('')

        # Extract text features
        print("Extracting text features...")
        text_features = df['full_text'].apply(self.extract_text_features)
        text_features_df = pd.DataFrame(text_features.tolist())

        # Extract sentiment features
        print("Extracting sentiment features...")
        sentiment_features = df['full_text'].apply(self.extract_sentiment_features)
        sentiment_features_df = pd.DataFrame(sentiment_features.tolist())

        # Extract drama keywords
        print("Extracting drama keywords...")
        drama_features = df['full_text'].apply(self.extract_drama_keywords)
        drama_features_df = pd.DataFrame(drama_features.tolist())

        # Combine all features
        result_df = pd.concat([
            df,
            text_features_df,
            sentiment_features_df,
            drama_features_df
        ], axis=1)

        return result_df

    def extract_comment_features(
        self,
        posts_df: pd.DataFrame,
        comments_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Extract aggregated features from comments for each post.

        Args:
            posts_df: DataFrame with posts
            comments_df: DataFrame with comments

        Returns:
            DataFrame with comment-based features
        """
        if comments_df.empty:
            # Return posts with zero comment features
            comment_cols = {
                'comment_count': 0,
                'avg_comment_length': 0,
                'comment_sentiment_mean': 0,
                'comment_sentiment_std': 0,
                'comment_score_mean': 0,
                'comment_score_std': 0,
                'deleted_author_ratio': 0,
                'comment_velocity': 0,
            }
            for col, val in comment_cols.items():
                posts_df[col] = val
            return posts_df

        # Calculate comment-level sentiment
        print("Analyzing comment sentiments...")
        comments_df['sentiment'] = comments_df['body'].apply(
            lambda x: self.vader.polarity_scores(str(x))['compound'] if pd.notna(x) else 0
        )

        # Aggregate by post
        comment_agg = comments_df.groupby('post_id').agg({
            'comment_id': 'count',
            'body': lambda x: np.mean([len(str(b)) for b in x]),
            'sentiment': ['mean', 'std'],
            'score': ['mean', 'std'],
            'author': lambda x: (x == '[deleted]').sum() / len(x),
            'created_utc': lambda x: len(x) / ((max(x) - min(x)).total_seconds() / 3600 + 1)
        }).reset_index()

        # Flatten column names
        comment_agg.columns = [
            'post_id',
            'comment_count',
            'avg_comment_length',
            'comment_sentiment_mean',
            'comment_sentiment_std',
            'comment_score_mean',
            'comment_score_std',
            'deleted_author_ratio',
            'comment_velocity'  # comments per hour
        ]

        # Fill NaN with 0
        comment_agg = comment_agg.fillna(0)

        # Merge with posts
        result_df = posts_df.merge(comment_agg, on='post_id', how='left')
        result_df = result_df.fillna(0)

        return result_df

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create the target variable (is_drama) based on locked status.

        Args:
            df: DataFrame with posts

        Returns:
            DataFrame with target variable
        """
        df = df.copy()
        df['is_drama'] = df['is_locked'].astype(int)
        return df

    def engineer_features(
        self,
        posts_df: pd.DataFrame,
        comments_df: pd.DataFrame = None
    ) -> pd.DataFrame:
        """
        Complete feature engineering pipeline.

        Args:
            posts_df: DataFrame with Reddit posts
            comments_df: DataFrame with comments (optional)

        Returns:
            DataFrame with all engineered features
        """
        print("Starting feature engineering pipeline...")

        # Extract post features
        df = self.extract_post_features(posts_df)

        # Extract comment features if available
        if comments_df is not None and not comments_df.empty:
            df = self.extract_comment_features(df, comments_df)

        # Create target variable
        df = self.create_target_variable(df)

        # Calculate time-based features
        if 'created_utc' in df.columns:
            df['hour_of_day'] = pd.to_datetime(df['created_utc']).dt.hour
            df['day_of_week'] = pd.to_datetime(df['created_utc']).dt.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

        # Engagement ratios
        df['comment_to_score_ratio'] = df['num_comments'] / (df['score'] + 1)
        df['upvote_ratio_normalized'] = df['upvote_ratio'] * 100

        print(f"✓ Feature engineering complete! Shape: {df.shape}")
        print(f"✓ Total features: {df.shape[1]}")

        return df


def main():
    """Example usage of the DramaFeatureExtractor."""
    # Load data
    posts_df = pd.read_csv('data/raw/reddit_posts.csv')
    comments_df = pd.read_csv('data/raw/reddit_comments.csv')

    # Engineer features
    extractor = DramaFeatureExtractor()
    features_df = extractor.engineer_features(posts_df, comments_df)

    # Save processed data
    features_df.to_csv('data/processed/features.csv', index=False)
    print("\nFeatures saved to data/processed/features.csv")


if __name__ == "__main__":
    main()
