"""
Visualization utilities for Reddit Drama Predictor.

This module provides functions to create compelling visualizations
for data analysis and model evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import roc_curve, auc, confusion_matrix
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class DramaVisualizer:
    """Create visualizations for drama prediction analysis."""

    def __init__(self, output_dir: str = 'visualizations'):
        """
        Initialize visualizer.

        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_class_distribution(
        self,
        df: pd.DataFrame,
        save: bool = True
    ) -> None:
        """
        Plot distribution of locked vs non-locked posts.

        Args:
            df: DataFrame with is_locked column
            save: Whether to save the plot
        """
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))

        # Count plot
        counts = df['is_locked'].value_counts()
        colors = ['#2ecc71', '#e74c3c']
        ax[0].bar(['Not Locked', 'Locked'], counts.values, color=colors)
        ax[0].set_title('Distribution of Post Status', fontsize=14, fontweight='bold')
        ax[0].set_ylabel('Count')
        for i, v in enumerate(counts.values):
            ax[0].text(i, v + 50, str(v), ha='center', fontweight='bold')

        # Pie chart
        ax[1].pie(counts.values, labels=['Not Locked', 'Locked'], autopct='%1.1f%%',
                  colors=colors, startangle=90)
        ax[1].set_title('Percentage Distribution', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_drama_heatmap(
        self,
        df: pd.DataFrame,
        save: bool = True
    ) -> None:
        """
        Create heatmap of drama by subreddit and time.

        Args:
            df: DataFrame with subreddit, hour_of_day, and is_locked
            save: Whether to save the plot
        """
        if 'hour_of_day' not in df.columns:
            print("hour_of_day column not found, skipping heatmap")
            return

        # Calculate drama rate by subreddit and hour
        drama_by_time = df.groupby(['subreddit', 'hour_of_day'])['is_locked'].mean().reset_index()
        drama_pivot = drama_by_time.pivot(index='subreddit', columns='hour_of_day', values='is_locked')

        # Create heatmap
        plt.figure(figsize=(16, 8))
        sns.heatmap(drama_pivot, cmap='YlOrRd', annot=False, fmt='.2f',
                    cbar_kws={'label': 'Drama Rate (Locked Posts %)'})
        plt.title('Drama Heatmap: Locked Post Rate by Subreddit and Hour of Day',
                  fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Hour of Day', fontsize=12)
        plt.ylabel('Subreddit', fontsize=12)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/drama_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        model_name: str,
        top_n: int = 15,
        save: bool = True
    ) -> None:
        """
        Plot feature importance.

        Args:
            importance_df: DataFrame with feature and importance columns
            model_name: Name of the model
            top_n: Number of top features to show
            save: Whether to save the plot
        """
        # Get top N features
        top_features = importance_df.head(top_n).sort_values('importance')

        # Create horizontal bar plot
        plt.figure(figsize=(10, 8))
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_features)))
        plt.barh(range(len(top_features)), top_features['importance'], color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance - {model_name.upper()}',
                  fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/feature_importance_{model_name}.png',
                       dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        save: bool = True
    ) -> None:
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save: Whether to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                   xticklabels=['Not Locked', 'Locked'],
                   yticklabels=['Not Locked', 'Locked'])
        plt.title(f'Confusion Matrix - {model_name.upper()}',
                  fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/confusion_matrix_{model_name}.png',
                       dpi=300, bbox_inches='tight')
        plt.show()

    def plot_roc_curves(
        self,
        models_data: Dict,
        save: bool = True
    ) -> None:
        """
        Plot ROC curves for multiple models.

        Args:
            models_data: Dict with model names as keys and (y_true, y_pred_proba) tuples
            save: Whether to save the plot
        """
        plt.figure(figsize=(10, 8))

        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

        for i, (model_name, (y_true, y_pred_proba)) in enumerate(models_data.items()):
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)

            plt.plot(fpr, tpr, color=colors[i % len(colors)], lw=2,
                    label=f'{model_name} (AUC = {roc_auc:.3f})')

        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

    def create_wordcloud(
        self,
        text_series: pd.Series,
        title: str,
        save: bool = True,
        filename: str = 'wordcloud.png'
    ) -> None:
        """
        Create word cloud from text.

        Args:
            text_series: Series of text data
            title: Title for the plot
            save: Whether to save the plot
            filename: Filename to save
        """
        # Combine all text
        text = ' '.join(text_series.dropna().astype(str))

        # Create word cloud
        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color='white',
            colormap='Reds',
            max_words=100,
            relative_scaling=0.5,
            min_font_size=10
        ).generate(text)

        plt.figure(figsize=(16, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/{filename}', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_sentiment_distribution(
        self,
        df: pd.DataFrame,
        save: bool = True
    ) -> None:
        """
        Plot sentiment distribution by drama status.

        Args:
            df: DataFrame with sentiment scores and is_locked
            save: Whether to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # VADER compound
        axes[0, 0].hist([df[df['is_locked'] == False]['vader_compound'],
                        df[df['is_locked'] == True]['vader_compound']],
                       bins=30, label=['Not Locked', 'Locked'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[0, 0].set_title('VADER Compound Sentiment', fontweight='bold')
        axes[0, 0].set_xlabel('Sentiment Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()

        # TextBlob polarity
        axes[0, 1].hist([df[df['is_locked'] == False]['textblob_polarity'],
                        df[df['is_locked'] == True]['textblob_polarity']],
                       bins=30, label=['Not Locked', 'Locked'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[0, 1].set_title('TextBlob Polarity', fontweight='bold')
        axes[0, 1].set_xlabel('Polarity Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()

        # Profanity count
        axes[1, 0].hist([df[df['is_locked'] == False]['profanity_count'],
                        df[df['is_locked'] == True]['profanity_count']],
                       bins=20, label=['Not Locked', 'Locked'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[1, 0].set_title('Profanity Count', fontweight='bold')
        axes[1, 0].set_xlabel('Count')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()

        # Drama keywords
        axes[1, 1].hist([df[df['is_locked'] == False]['drama_keyword_count'],
                        df[df['is_locked'] == True]['drama_keyword_count']],
                       bins=20, label=['Not Locked', 'Locked'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[1, 1].set_title('Drama Keyword Count', fontweight='bold')
        axes[1, 1].set_xlabel('Count')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()

        plt.suptitle('Feature Distributions by Drama Status', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_model_comparison(
        self,
        results: Dict,
        save: bool = True
    ) -> None:
        """
        Plot model comparison across metrics.

        Args:
            results: Dictionary of model results
            save: Whether to save the plot
        """
        # Prepare data
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        models = list(results.keys())

        data = {metric: [results[model][metric] for model in models] for metric in metrics}
        df_results = pd.DataFrame(data, index=models)

        # Create grouped bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(models))
        width = 0.15

        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

        for i, (metric, color) in enumerate(zip(metrics, colors)):
            offset = width * (i - 2)
            ax.bar(x + offset, df_results[metric], width, label=metric.upper(), color=color)

        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in models])
        ax.legend(loc='lower right')
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_time_patterns(
        self,
        df: pd.DataFrame,
        save: bool = True
    ) -> None:
        """
        Plot drama patterns by time of day and day of week.

        Args:
            df: DataFrame with time features
            save: Whether to save the plot
        """
        if 'hour_of_day' not in df.columns or 'day_of_week' not in df.columns:
            print("Time columns not found, skipping time patterns plot")
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        # Drama rate by hour
        hour_drama = df.groupby('hour_of_day')['is_locked'].mean()
        axes[0].plot(hour_drama.index, hour_drama.values, marker='o', linewidth=2,
                    markersize=8, color='#e74c3c')
        axes[0].fill_between(hour_drama.index, hour_drama.values, alpha=0.3, color='#e74c3c')
        axes[0].set_xlabel('Hour of Day', fontsize=12)
        axes[0].set_ylabel('Drama Rate (% Locked)', fontsize=12)
        axes[0].set_title('Drama Rate by Hour of Day', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xticks(range(0, 24, 2))

        # Drama rate by day of week
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        day_drama = df.groupby('day_of_week')['is_locked'].mean()
        colors = ['#3498db' if i < 5 else '#e74c3c' for i in range(7)]
        axes[1].bar(range(7), day_drama.values, color=colors)
        axes[1].set_xlabel('Day of Week', fontsize=12)
        axes[1].set_ylabel('Drama Rate (% Locked)', fontsize=12)
        axes[1].set_title('Drama Rate by Day of Week', fontsize=14, fontweight='bold')
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(day_names)
        axes[1].grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/time_patterns.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Example usage of DramaVisualizer."""
    # Load data
    df = pd.read_csv('data/processed/features.csv')

    # Create visualizer
    viz = DramaVisualizer()

    # Create visualizations
    viz.plot_class_distribution(df)
    viz.plot_drama_heatmap(df)
    viz.plot_sentiment_distribution(df)
    viz.plot_time_patterns(df)

    print(f"\n✓ Visualizations saved to {viz.output_dir}/")


if __name__ == "__main__":
    main()
