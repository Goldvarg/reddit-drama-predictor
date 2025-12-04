# Reddit Drama Predictor

A machine learning project that predicts whether Reddit posts will be judged negatively by the community. Built using real data from r/AmITheAsshole (AITA), one of Reddit's most drama-prone subreddits.

## What's This About?

AITA is a subreddit where people post about interpersonal conflicts and ask the community to judge whether they're in the wrong. The community votes using specific verdicts:
- **NTA** (Not The Asshole) - you're fine
- **NAH** (No Assholes Here) - nobody's wrong
- **YTA** (You're The Asshole) - you messed up
- **ESH** (Everyone Sucks Here) - everyone's wrong

I wanted to see if we could predict whether a post would get a negative verdict (YTA or ESH) just by analyzing the text. Turns out it's harder than expected - but we learned some interesting stuff along the way.

## The Data

Used 10,000 real AITA posts from a [public Hugging Face dataset](https://huggingface.co/datasets/OsamaBsher/AITA-Reddit-Dataset). Each post includes the title, full text, verdict, and top comments.

The breakdown:
- **76.3%** received positive verdicts (NTA/NAH)
- **23.7%** received negative verdicts (YTA/ESH)

![Verdict Distribution](visualizations/verdict_breakdown.png)

## What We Tried

Extracted a bunch of features from each post:
- **Text stats**: word count, sentence count, punctuation usage, caps ratio
- **Sentiment**: VADER and TextBlob scores for negativity/positivity
- **Drama keywords**: words like "divorce", "cheating", "toxic", "inheritance", etc.
- **Comment sentiment**: how the top comments felt about the post
- **Post score**: Reddit upvotes

Then trained three models:
- Logistic Regression
- Random Forest
- XGBoost

## Results (The Honest Truth)

This is a tough prediction problem. The models achieved:

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | 55.5% | 0.594 |
| Random Forest | 74.6% | 0.586 |
| XGBoost | 75.2% | 0.566 |

![Model Comparison](visualizations/model_comparison.png)

The ROC-AUC scores hovering around 0.55-0.59 tell us the models are doing slightly better than random guessing, but not by much. This makes sense - predicting how a crowd will judge a moral dilemma is genuinely difficult.

![ROC Curves](visualizations/roc_curves.png)

## What Actually Matters (Feature Importance)

The Random Forest model found these features most useful:

![Feature Importance](visualizations/feature_importance_random_forest.png)

Some patterns:
- **Comment sentiment** matters a lot - if the top comments are harsh, the verdict tends to be negative
- **Text length** has some predictive power
- **Drama keywords** help but aren't magic bullets

## Sentiment Distribution

Interesting to see how sentiment differs between verdict types:

![Sentiment Distribution](visualizations/sentiment_distribution.png)

Posts that get YTA/ESH verdicts tend to have similar sentiment distributions to NTA posts - the difference isn't obvious from sentiment alone.

## Word Clouds

Words commonly appearing in drama posts (YTA/ESH):

![Drama Words](visualizations/wordcloud_drama.png)

Words in non-drama posts (NTA/NAH):

![Non-Drama Words](visualizations/wordcloud_not_drama.png)

The overlap is substantial - turns out people write about similar topics regardless of whether they're the asshole.

## Project Structure

```
reddit-drama-predictor/
├── data/
│   ├── raw/aita_posts.csv        # Original AITA posts
│   └── processed/features.csv    # Engineered features
├── notebooks/                     # Jupyter analysis notebooks
├── src/
│   ├── feature_engineering/       # Feature extraction code
│   ├── modeling/                  # ML training code
│   └── utils/                     # Visualization helpers
└── visualizations/                # Generated plots
```

## Running It Yourself

The notebooks walk through the whole process:
1. `01_data_collection_and_eda.ipynb` - data exploration and feature engineering
2. `02_model_training_and_evaluation.ipynb` - model training and evaluation

## Takeaways

- Predicting moral judgments from text alone is hard (duh)
- Comment sentiment is actually more predictive than post sentiment
- Drama keywords help but don't tell the whole story
- Class imbalance (76% vs 24%) makes this a challenging classification problem
- Sometimes the most honest result is "we can do slightly better than random"

This was more of a learning exercise than a production system. If you wanted to improve it, you'd probably need more sophisticated NLP (transformers, etc.) and maybe incorporate more context about the relationships and situations described.
