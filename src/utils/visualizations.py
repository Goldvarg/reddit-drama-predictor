"""
Visualization utilities for Reddit Drama Predictor.

Creates visualizations for data analysis and model evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import roc_curve, auc, confusion_matrix
from typing import Dict
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class DramaVisualizer:
    """Create visualizations for drama prediction analysis."""

    def __init__(self, output_dir: str = 'visualizations'):
        """Initialize visualizer."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_class_distribution(self, df: pd.DataFrame, save: bool = True) -> None:
        """Plot distribution of drama vs non-drama posts."""
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))

        counts = df['is_drama'].value_counts()
        colors = ['#2ecc71', '#e74c3c']
        labels = ['NTA/NAH\n(Not Drama)', 'YTA/ESH\n(Drama)']

        ax[0].bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors)
        ax[0].set_title('Distribution of Verdicts', fontsize=14, fontweight='bold')
        ax[0].set_ylabel('Count')
        for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
            ax[0].text(i, v + 50, str(v), ha='center', fontweight='bold')

        ax[1].pie([counts.get(0, 0), counts.get(1, 0)], labels=labels, autopct='%1.1f%%',
                  colors=colors, startangle=90)
        ax[1].set_title('Percentage Distribution', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/class_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_verdict_breakdown(self, df: pd.DataFrame, save: bool = True) -> None:
        """Plot breakdown of all verdict types."""
        plt.figure(figsize=(10, 6))

        verdict_counts = df['verdict_clean'].value_counts()
        colors = {'nta': '#2ecc71', 'nah': '#27ae60', 'yta': '#e74c3c', 'esh': '#c0392b'}
        bar_colors = [colors.get(v, '#3498db') for v in verdict_counts.index]

        plt.bar(verdict_counts.index.str.upper(), verdict_counts.values, color=bar_colors)
        plt.title('Distribution of AITA Verdicts', fontsize=14, fontweight='bold')
        plt.xlabel('Verdict')
        plt.ylabel('Count')

        for i, v in enumerate(verdict_counts.values):
            plt.text(i, v + 50, str(v), ha='center', fontweight='bold')

        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/verdict_breakdown.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        model_name: str,
        top_n: int = 15,
        save: bool = True
    ) -> None:
        """Plot feature importance."""
        top_features = importance_df.head(top_n).sort_values('importance')

        plt.figure(figsize=(10, 8))
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_features)))
        plt.barh(range(len(top_features)), top_features['importance'], color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance - {model_name.replace("_", " ").title()}',
                  fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/feature_importance_{model_name}.png',
                       dpi=300, bbox_inches='tight')
        plt.close()

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        save: bool = True
    ) -> None:
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                   xticklabels=['NTA/NAH', 'YTA/ESH'],
                   yticklabels=['NTA/NAH', 'YTA/ESH'])
        plt.title(f'Confusion Matrix - {model_name.replace("_", " ").title()}',
                  fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/confusion_matrix_{model_name}.png',
                       dpi=300, bbox_inches='tight')
        plt.close()

    def plot_roc_curves(self, models_data: Dict, save: bool = True) -> None:
        """Plot ROC curves for multiple models."""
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
        plt.close()

    def create_wordcloud(
        self,
        text_series: pd.Series,
        title: str,
        save: bool = True,
        filename: str = 'wordcloud.png'
    ) -> None:
        """Create word cloud from text."""
        text = ' '.join(text_series.dropna().astype(str))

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
        plt.close()

    def plot_sentiment_distribution(self, df: pd.DataFrame, save: bool = True) -> None:
        """Plot sentiment distribution by drama status."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # VADER compound
        axes[0, 0].hist([df[df['is_drama'] == 0]['vader_compound'],
                        df[df['is_drama'] == 1]['vader_compound']],
                       bins=30, label=['NTA/NAH', 'YTA/ESH'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[0, 0].set_title('VADER Compound Sentiment', fontweight='bold')
        axes[0, 0].set_xlabel('Sentiment Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()

        # TextBlob polarity
        axes[0, 1].hist([df[df['is_drama'] == 0]['textblob_polarity'],
                        df[df['is_drama'] == 1]['textblob_polarity']],
                       bins=30, label=['NTA/NAH', 'YTA/ESH'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[0, 1].set_title('TextBlob Polarity', fontweight='bold')
        axes[0, 1].set_xlabel('Polarity Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()

        # Profanity count
        axes[1, 0].hist([df[df['is_drama'] == 0]['profanity_count'],
                        df[df['is_drama'] == 1]['profanity_count']],
                       bins=20, label=['NTA/NAH', 'YTA/ESH'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[1, 0].set_title('Profanity Count', fontweight='bold')
        axes[1, 0].set_xlabel('Count')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()

        # Drama keywords
        axes[1, 1].hist([df[df['is_drama'] == 0]['drama_keyword_count'],
                        df[df['is_drama'] == 1]['drama_keyword_count']],
                       bins=20, label=['NTA/NAH', 'YTA/ESH'], color=['#2ecc71', '#e74c3c'], alpha=0.7)
        axes[1, 1].set_title('Drama Keyword Count', fontweight='bold')
        axes[1, 1].set_xlabel('Count')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()

        plt.suptitle('Feature Distributions by Verdict Type', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_model_comparison(self, results: Dict, save: bool = True) -> None:
        """Plot model comparison across metrics."""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        models = list(results.keys())

        data = {metric: [results[model][metric] for model in models] for metric in metrics}
        df_results = pd.DataFrame(data, index=models)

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
        plt.close()

    def plot_text_length_distribution(self, df: pd.DataFrame, save: bool = True) -> None:
        """Plot text length distribution by verdict."""
        plt.figure(figsize=(12, 6))

        drama = df[df['is_drama'] == 1]['word_count']
        not_drama = df[df['is_drama'] == 0]['word_count']

        plt.hist([not_drama, drama], bins=50, label=['NTA/NAH', 'YTA/ESH'],
                 color=['#2ecc71', '#e74c3c'], alpha=0.7)
        plt.xlabel('Word Count', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Post Length Distribution by Verdict', fontsize=14, fontweight='bold')
        plt.legend()
        plt.xlim(0, 2000)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.output_dir}/text_length_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
