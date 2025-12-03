# Data Directory

This directory contains the raw and processed data for the Reddit Drama Predictor project.

## Directory Structure

```
data/
├── raw/              # Raw data from Reddit API or sample generator
│   ├── reddit_posts.csv
│   └── reddit_comments.csv
└── processed/        # Processed data with engineered features
    └── features.csv
```

## Getting Data

You have two options for obtaining data:

### Option 1: Generate Sample Data (Recommended for Demo)

The easiest way to get started is to generate sample data:

```python
from src.data_collection.sample_data_generator import SampleDataGenerator

generator = SampleDataGenerator(random_state=42)
posts_df, comments_df = generator.generate_dataset(n_posts=5000)
```

Or run from command line:
```bash
python src/data_collection/sample_data_generator.py
```

This will create:
- `raw/reddit_posts.csv` - ~5,000 synthetic Reddit posts
- `raw/reddit_comments.csv` - Synthetic comments for those posts

### Option 2: Collect Real Data from Reddit API

To collect real Reddit data, you'll need:

1. **Get Reddit API Credentials**:
   - Go to https://www.reddit.com/prefs/apps
   - Click "Create App" or "Create Another App"
   - Select "script" as the app type
   - Note your `client_id` and `client_secret`

2. **Set Up Environment Variables**:
   ```bash
   cp .env.example .env
   ```

   Edit `.env` and add your credentials:
   ```
   REDDIT_CLIENT_ID=your_client_id_here
   REDDIT_CLIENT_SECRET=your_client_secret_here
   REDDIT_USER_AGENT=DramaPredictor/1.0
   ```

3. **Collect Data**:
   ```python
   from src.data_collection.reddit_collector import RedditDramaCollector

   collector = RedditDramaCollector()
   posts_df, comments_df = collector.collect_dataset(
       posts_per_subreddit=1000,
       collect_comments=True
   )
   ```

### Option 3: Use Public Datasets

You can also use existing Reddit datasets:

- **Pushshift Reddit Data**: https://files.pushshift.io/reddit/
- **Kaggle Datasets**: Search for "Reddit" datasets on Kaggle
- **Academic Datasets**: Check academic repositories for Reddit research data

## Data Schema

### Posts Data (`reddit_posts.csv`)

| Column | Type | Description |
|--------|------|-------------|
| post_id | str | Unique Reddit post ID |
| subreddit | str | Subreddit name |
| title | str | Post title |
| selftext | str | Post body text |
| author | str | Post author username |
| created_utc | datetime | Post creation timestamp |
| score | int | Post score (upvotes - downvotes) |
| upvote_ratio | float | Ratio of upvotes (0-1) |
| num_comments | int | Number of comments |
| is_locked | bool | Whether post is locked by moderators |
| is_archived | bool | Whether post is archived |
| over_18 | bool | NSFW flag |
| permalink | str | Reddit permalink |
| link_flair_text | str | Post flair text |

### Comments Data (`reddit_comments.csv`)

| Column | Type | Description |
|--------|------|-------------|
| comment_id | str | Unique comment ID |
| post_id | str | Parent post ID |
| author | str | Comment author |
| body | str | Comment text |
| created_utc | datetime | Comment creation timestamp |
| score | int | Comment score |
| is_submitter | bool | Whether commenter is OP |
| parent_id | str | Parent comment/post ID |
| depth | int | Comment depth in thread |

### Processed Features (`features.csv`)

Contains all post data plus 30+ engineered features including:
- Text statistics (length, word count, etc.)
- Sentiment scores (VADER, TextBlob)
- Drama keyword counts
- Comment aggregates (velocity, sentiment, etc.)
- Time-based features
- Target variable (`is_drama`)

## Data Statistics

Sample dataset statistics (5,000 posts):
- **Total Posts**: 5,000
- **Locked Posts**: ~750 (15%)
- **Total Comments**: ~100,000
- **Subreddits**: 6 drama-prone subreddits
- **Date Range**: Last 12 months

## Notes

- Raw data files (`*.csv`, `*.json`) are in `.gitignore` to avoid large file commits
- Sample data is automatically generated with realistic patterns
- Real Reddit data collection respects API rate limits
- All timestamps are in UTC
