"""
Model Training and Evaluation for Reddit Drama Prediction.

Trains ML models to predict whether an AITA post will receive a negative verdict
(YTA/ESH) based on text features, sentiment, and comment patterns.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import joblib
import json
from typing import Dict, Tuple
import os


class DramaPredictor:
    """Train and evaluate models for drama prediction."""

    # Features to use for modeling
    FEATURE_COLUMNS = [
        # Text features
        'text_length', 'word_count', 'avg_word_length', 'sentence_count',
        'question_marks', 'exclamation_marks', 'caps_ratio', 'profanity_count',
        # Sentiment features
        'vader_negative', 'vader_neutral', 'vader_positive', 'vader_compound',
        'textblob_polarity', 'textblob_subjectivity',
        # Drama keywords
        'drama_keyword_count', 'drama_keyword_ratio',
        # Comment features
        'comment_sentiment_mean', 'comment_sentiment_std',
        # Score (normalized)
        'score_normalized',
    ]

    def __init__(self, random_state: int = 42):
        """Initialize the DramaPredictor."""
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.feature_importance = {}

    def prepare_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        balance_data: bool = True
    ) -> Tuple:
        """Prepare data for modeling."""
        # Select features that exist in the dataframe
        available_features = [col for col in self.FEATURE_COLUMNS if col in df.columns]
        print(f"Using {len(available_features)} features: {available_features}")

        X = df[available_features].copy()
        y = df['is_drama'].copy()

        # Handle missing values
        X = X.fillna(0)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Balance training data using SMOTE
        if balance_data and y_train.sum() > 0:
            print(f"Original class distribution: {y_train.value_counts().to_dict()}")
            smote = SMOTE(random_state=self.random_state)
            X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
            print(f"Balanced class distribution: {pd.Series(y_train).value_counts().to_dict()}")

        # Store feature names
        self.feature_names = available_features

        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_logistic_regression(self, X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
        """Train Logistic Regression model."""
        print("\nTraining Logistic Regression...")
        model = LogisticRegression(random_state=self.random_state, max_iter=1000, C=1.0)
        model.fit(X_train, y_train)
        self.models['logistic_regression'] = model

        self.feature_importance['logistic_regression'] = pd.DataFrame({
            'feature': self.feature_names,
            'importance': np.abs(model.coef_[0])
        }).sort_values('importance', ascending=False)

        return model

    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
        """Train Random Forest model."""
        print("\nTraining Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=self.random_state, n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['random_forest'] = model

        self.feature_importance['random_forest'] = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        return model

    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray) -> xgb.XGBClassifier:
        """Train XGBoost model."""
        print("\nTraining XGBoost...")
        model = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=self.random_state, n_jobs=-1, eval_metric='logloss'
        )
        model.fit(X_train, y_train)
        self.models['xgboost'] = model

        self.feature_importance['xgboost'] = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        return model

    def evaluate_model(self, model, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> Dict:
        """Evaluate a trained model."""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        }

        self.results[model_name] = metrics

        print(f"\n{model_name.upper()} Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")

        return metrics

    def train_all_models(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """Train and evaluate all models."""
        lr_model = self.train_logistic_regression(X_train, y_train)
        rf_model = self.train_random_forest(X_train, y_train)
        xgb_model = self.train_xgboost(X_train, y_train)

        self.evaluate_model(lr_model, X_test, y_test, 'logistic_regression')
        self.evaluate_model(rf_model, X_test, y_test, 'random_forest')
        self.evaluate_model(xgb_model, X_test, y_test, 'xgboost')

        return self.results

    def predict_drama_score(self, features: pd.DataFrame, model_name: str = 'xgboost') -> np.ndarray:
        """Predict drama likelihood score (0-100%)."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained yet")

        model = self.models[model_name]
        available_features = [f for f in self.feature_names if f in features.columns]
        features_scaled = self.scaler.transform(features[available_features].fillna(0))
        proba = model.predict_proba(features_scaled)[:, 1]
        drama_score = (proba * 100).round(2)

        return drama_score

    def save_models(self, output_dir: str = 'models'):
        """Save all trained models and scalers."""
        os.makedirs(output_dir, exist_ok=True)

        for name, model in self.models.items():
            joblib.dump(model, f"{output_dir}/{name}_model.pkl")

        joblib.dump(self.scaler, f"{output_dir}/scaler.pkl")

        with open(f"{output_dir}/feature_names.json", 'w') as f:
            json.dump(self.feature_names, f)

        with open(f"{output_dir}/results.json", 'w') as f:
            json.dump(self.results, f, indent=2)

        for name, importance_df in self.feature_importance.items():
            importance_df.to_csv(f"{output_dir}/{name}_feature_importance.csv", index=False)

        print(f"\nModels saved to {output_dir}/")

    def load_models(self, model_dir: str = 'models'):
        """Load trained models."""
        self.scaler = joblib.load(f"{model_dir}/scaler.pkl")

        with open(f"{model_dir}/feature_names.json", 'r') as f:
            self.feature_names = json.load(f)

        for model_name in ['logistic_regression', 'random_forest', 'xgboost']:
            model_path = f"{model_dir}/{model_name}_model.pkl"
            if os.path.exists(model_path):
                self.models[model_name] = joblib.load(model_path)

        print(f"Models loaded from {model_dir}/")
