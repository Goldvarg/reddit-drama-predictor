"""
Generate sample/demo data for the Reddit Drama Predictor.

This module creates synthetic Reddit data for demonstration and testing purposes.
Users can use this to test the pipeline before collecting real data from Reddit API.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os


class SampleDataGenerator:
    """Generate synthetic Reddit data for testing."""

    SUBREDDITS = [
        'AmItheAsshole', 'relationship_advice', 'unpopularopinion',
        'TrueOffMyChest', 'relationships', 'tifu'
    ]

    DRAMA_TITLES = [
        "AITA for telling my sister she can't come to my wedding?",
        "My boyfriend cheated on me with my best friend",
        "I think my roommate is stealing from me",
        "Update: I confronted my toxic coworker",
        "My parents are threatening to disown me",
        "AITA for refusing to babysit my entitled sister's kids?",
        "My partner won't stop lying to me",
        "I caught my spouse having an affair",
        "My in-laws are ruining my marriage",
        "AITA for calling out my friend's racist comments?",
    ]

    NORMAL_TITLES = [
        "What's your favorite recipe for pasta?",
        "Just wanted to share my graduation photos!",
        "Advice on choosing a laptop for college",
        "Beautiful sunset I captured today",
        "What book are you currently reading?",
        "Tips for staying productive while working from home",
        "My dog learned a new trick today!",
        "Recommendations for beginner-friendly hiking trails",
        "Update: I got the job I interviewed for!",
        "What's your go-to comfort food?",
    ]

    DRAMA_WORDS = [
        'toxic', 'abusive', 'cheating', 'liar', 'manipulation', 'disrespect',
        'betrayal', 'narcissist', 'gaslighting', 'divorce', 'lawsuit', 'theft',
        'racist', 'sexist', 'harassment', 'entitled', 'rude', 'threatening'
    ]

    NORMAL_WORDS = [
        'happy', 'grateful', 'wonderful', 'amazing', 'helpful', 'kind',
        'supportive', 'positive', 'great', 'love', 'appreciate', 'thank you'
    ]

    def __init__(self, random_state: int = 42):
        """
        Initialize generator.

        Args:
            random_state: Random seed for reproducibility
        """
        np.random.seed(random_state)
        random.seed(random_state)

    def generate_text(self, is_drama: bool, length: int = 100) -> str:
        """
        Generate sample text content.

        Args:
            is_drama: Whether this is drama content
            length: Approximate word count

        Returns:
            Generated text
        """
        words = self.DRAMA_WORDS if is_drama else self.NORMAL_WORDS
        text_words = random.choices(words, k=min(length, len(words) * 3))

        # Add some filler
        filler = [
            'so', 'and', 'but', 'the', 'a', 'I', 'you', 'they', 'we',
            'very', 'really', 'just', 'because', 'when', 'where', 'how'
        ]
        text_words.extend(random.choices(filler, k=length - len(text_words)))
        random.shuffle(text_words)

        return ' '.join(text_words[:length])

    def generate_posts(self, n_samples: int = 5000) -> pd.DataFrame:
        """
        Generate sample posts.

        Args:
            n_samples: Number of posts to generate

        Returns:
            DataFrame with synthetic post data
        """
        # Drama ratio: ~15% of posts are locked (drama)
        n_drama = int(n_samples * 0.15)
        n_normal = n_samples - n_drama

        posts = []
        post_id = 1000000

        # Generate drama posts
        for _ in range(n_drama):
            subreddit = random.choice(self.SUBREDDITS)
            title = random.choice(self.DRAMA_TITLES)
            selftext = self.generate_text(is_drama=True, length=random.randint(50, 300))

            # Drama posts tend to have more engagement
            score = random.randint(500, 5000)
            num_comments = random.randint(100, 1000)
            upvote_ratio = random.uniform(0.5, 0.9)

            post = {
                'post_id': f't3_{post_id}',
                'subreddit': subreddit,
                'title': title,
                'selftext': selftext,
                'author': f'user_{random.randint(1, 10000)}',
                'created_utc': datetime.now() - timedelta(days=random.randint(1, 365)),
                'score': score,
                'upvote_ratio': upvote_ratio,
                'num_comments': num_comments,
                'is_locked': True,
                'is_archived': random.choice([True, False]),
                'over_18': random.choice([True, False]),
                'spoiler': False,
                'stickied': False,
                'permalink': f'/r/{subreddit}/comments/{post_id}/',
                'url': f'https://reddit.com/r/{subreddit}/comments/{post_id}/',
                'link_flair_text': random.choice(['Discussion', 'Question', 'Update', None]),
            }
            posts.append(post)
            post_id += 1

        # Generate normal posts
        for _ in range(n_normal):
            subreddit = random.choice(self.SUBREDDITS)
            title = random.choice(self.NORMAL_TITLES)
            selftext = self.generate_text(is_drama=False, length=random.randint(20, 150))

            score = random.randint(10, 500)
            num_comments = random.randint(5, 100)
            upvote_ratio = random.uniform(0.8, 0.99)

            post = {
                'post_id': f't3_{post_id}',
                'subreddit': subreddit,
                'title': title,
                'selftext': selftext,
                'author': f'user_{random.randint(1, 10000)}',
                'created_utc': datetime.now() - timedelta(days=random.randint(1, 365)),
                'score': score,
                'upvote_ratio': upvote_ratio,
                'num_comments': num_comments,
                'is_locked': False,
                'is_archived': random.choice([True, False]),
                'over_18': False,
                'spoiler': False,
                'stickied': False,
                'permalink': f'/r/{subreddit}/comments/{post_id}/',
                'url': f'https://reddit.com/r/{subreddit}/comments/{post_id}/',
                'link_flair_text': random.choice(['Discussion', 'Question', None]),
            }
            posts.append(post)
            post_id += 1

        df = pd.DataFrame(posts)
        return df

    def generate_comments(self, posts_df: pd.DataFrame, avg_comments_per_post: int = 20) -> pd.DataFrame:
        """
        Generate sample comments for posts.

        Args:
            posts_df: DataFrame with posts
            avg_comments_per_post: Average number of comments per post

        Returns:
            DataFrame with synthetic comments
        """
        comments = []
        comment_id = 5000000

        for _, post in posts_df.iterrows():
            # Drama posts get more comments
            if post['is_locked']:
                n_comments = random.randint(30, 100)
            else:
                n_comments = random.randint(5, 30)

            post_created = pd.to_datetime(post['created_utc'])

            for i in range(n_comments):
                is_drama_comment = post['is_locked'] and random.random() > 0.3
                body = self.generate_text(is_drama=is_drama_comment, length=random.randint(10, 50))

                # Drama comments tend to have more extreme scores
                if is_drama_comment:
                    score = random.randint(-50, 200)
                else:
                    score = random.randint(1, 50)

                # Comments are created after the post
                comment_created = post_created + timedelta(
                    hours=random.uniform(0, 24),
                    minutes=random.uniform(0, 60)
                )

                comment = {
                    'comment_id': f't1_{comment_id}',
                    'post_id': post['post_id'],
                    'author': f'user_{random.randint(1, 10000)}' if random.random() > 0.1 else '[deleted]',
                    'body': body,
                    'created_utc': comment_created,
                    'score': score,
                    'is_submitter': random.random() < 0.1,
                    'parent_id': post['post_id'],
                    'depth': random.randint(0, 3),
                }
                comments.append(comment)
                comment_id += 1

        df = pd.DataFrame(comments)
        return df

    def generate_dataset(
        self,
        n_posts: int = 5000,
        output_dir: str = 'data/raw'
    ) -> tuple:
        """
        Generate complete sample dataset.

        Args:
            n_posts: Number of posts to generate
            output_dir: Directory to save the data

        Returns:
            Tuple of (posts_df, comments_df)
        """
        print(f"Generating {n_posts} sample posts...")
        posts_df = self.generate_posts(n_posts)

        print("Generating comments...")
        comments_df = self.generate_comments(posts_df)

        # Save to disk
        os.makedirs(output_dir, exist_ok=True)
        posts_df.to_csv(f"{output_dir}/reddit_posts.csv", index=False)
        comments_df.to_csv(f"{output_dir}/reddit_comments.csv", index=False)

        print(f"\n✓ Generated {len(posts_df)} posts and {len(comments_df)} comments")
        print(f"✓ Drama posts (locked): {posts_df['is_locked'].sum()}")
        print(f"✓ Normal posts: {(~posts_df['is_locked']).sum()}")
        print(f"✓ Data saved to {output_dir}/")

        return posts_df, comments_df


def main():
    """Generate sample dataset."""
    generator = SampleDataGenerator(random_state=42)
    posts_df, comments_df = generator.generate_dataset(n_posts=5000)

    print("\nSample post:")
    print(posts_df.iloc[0][['title', 'subreddit', 'score', 'is_locked']])


if __name__ == "__main__":
    main()
