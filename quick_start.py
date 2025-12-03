"""
Quick Start Script for Reddit Drama Predictor

This script runs the complete pipeline:
1. Generate sample data
2. Engineer features
3. Train models
4. Generate visualizations
5. Save everything

Run: python quick_start.py
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_collection.sample_data_generator import SampleDataGenerator
from src.feature_engineering.features import DramaFeatureExtractor
from src.modeling.train import DramaPredictor
from src.utils.visualizations import DramaVisualizer
import pandas as pd


def main():
    """Run the complete Reddit Drama Predictor pipeline."""

    print("=" * 70)
    print("REDDIT DRAMA PREDICTOR - QUICK START")
    print("=" * 70)

    # Step 1: Generate sample data
    print("\n[1/5] Generating sample data...")
    generator = SampleDataGenerator(random_state=42)
    posts_df, comments_df = generator.generate_dataset(n_posts=5000)

    # Step 2: Engineer features
    print("\n[2/5] Engineering features...")
    extractor = DramaFeatureExtractor()
    features_df = extractor.engineer_features(posts_df, comments_df)

    # Step 3: Train models
    print("\n[3/5] Training models...")
    predictor = DramaPredictor(random_state=42)
    X_train, X_test, y_train, y_test = predictor.prepare_data(
        features_df,
        test_size=0.2,
        balance_data=True
    )
    results = predictor.train_all_models(X_train, X_test, y_train, y_test)

    # Step 4: Generate visualizations
    print("\n[4/5] Creating visualizations...")
    viz = DramaVisualizer()

    # Key visualizations
    viz.plot_class_distribution(features_df, save=True)
    viz.plot_drama_heatmap(features_df, save=True)
    viz.plot_sentiment_distribution(features_df, save=True)
    viz.plot_time_patterns(features_df, save=True)
    viz.plot_model_comparison(results, save=True)

    # Feature importance
    for model_name, importance_df in predictor.feature_importance.items():
        viz.plot_feature_importance(importance_df, model_name, save=True)

    # ROC curves
    roc_data = {}
    for model_name, model in predictor.models.items():
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        roc_data[model_name.replace('_', ' ').title()] = (y_test, y_pred_proba)
    viz.plot_roc_curves(roc_data, save=True)

    # Word clouds
    drama_posts = features_df[features_df['is_locked'] == True]
    normal_posts = features_df[features_df['is_locked'] == False]
    viz.create_wordcloud(drama_posts['full_text'],
                        'Drama Posts Word Cloud',
                        filename='wordcloud_drama.png')
    viz.create_wordcloud(normal_posts['full_text'],
                        'Normal Posts Word Cloud',
                        filename='wordcloud_normal.png')

    # Step 5: Save models
    print("\n[5/5] Saving models...")
    predictor.save_models()

    # Print final results
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)

    print("\n📊 Model Performance:")
    results_df = pd.DataFrame(results).T
    print(results_df[['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']].to_string())

    print("\n✅ Generated Files:")
    print(f"  • Data: data/raw/*.csv")
    print(f"  • Features: data/processed/features.csv")
    print(f"  • Models: models/*.pkl")
    print(f"  • Visualizations: visualizations/*.png")

    print("\n🎯 Next Steps:")
    print(f"  • Check visualizations/ folder for plots")
    print(f"  • Open notebooks/ for interactive analysis")
    print(f"  • Use models/ for predictions on new data")

    print("\n" + "=" * 70)
    print("Happy Drama Predicting! 🔥")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
