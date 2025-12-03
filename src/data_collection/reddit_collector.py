"""
Reddit Data Collector using PRAW (Python Reddit API Wrapper).

This module collects posts and comments from drama-prone subreddits,
identifying both locked and non-locked posts for drama prediction modeling.
"""

import praw
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional
import time
from tqdm import tqdm
import os
from dotenv import load_dotenv

load_dotenv()


class RedditDramaCollector:
    """Collects Reddit posts and comments for drama prediction."""

    DRAMA_SUBREDDITS = [
        'AmItheAsshole',
        'relationship_advice',
        'unpopularopinion',
        'TrueOffMyChest',
        'relationships',
        'AdviceAnimals',
        'tifu',
        'ChoosingBeggars',
        'EntitledPeople'
    ]

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        user_agent: Optional[str] = None
    ):
        """
        Initialize Reddit API connection.

        Args:
            client_id: Reddit API client ID (or uses REDDIT_CLIENT_ID env var)
            client_secret: Reddit API client secret (or uses REDDIT_CLIENT_SECRET env var)
            user_agent: User agent string (or uses REDDIT_USER_AGENT env var)
        """
        self.client_id = client_id or os.getenv('REDDIT_CLIENT_ID')
        self.client_secret = client_secret or os.getenv('REDDIT_CLIENT_SECRET')
        self.user_agent = user_agent or os.getenv('REDDIT_USER_AGENT', 'DramaPredictor/1.0')

        if not all([self.client_id, self.client_secret]):
            print("Warning: Reddit API credentials not provided.")
            print("Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET environment variables")
            print("or pass them as parameters. Data collection will not work without credentials.")
            self.reddit = None
        else:
            self.reddit = praw.Reddit(
                client_id=self.client_id,
                client_secret=self.client_secret,
                user_agent=self.user_agent
            )

    def collect_posts(
        self,
        subreddit_name: str,
        limit: int = 1000,
        time_filter: str = 'all',
        sort: str = 'top'
    ) -> pd.DataFrame:
        """
        Collect posts from a subreddit.

        Args:
            subreddit_name: Name of the subreddit
            limit: Maximum number of posts to collect
            time_filter: Time filter for posts ('all', 'year', 'month', 'week', 'day')
            sort: Sort method ('top', 'hot', 'new', 'controversial')

        Returns:
            DataFrame with post data
        """
        if not self.reddit:
            raise ValueError("Reddit API not initialized. Please provide credentials.")

        subreddit = self.reddit.subreddit(subreddit_name)
        posts_data = []

        if sort == 'top':
            posts = subreddit.top(time_filter=time_filter, limit=limit)
        elif sort == 'hot':
            posts = subreddit.hot(limit=limit)
        elif sort == 'new':
            posts = subreddit.new(limit=limit)
        elif sort == 'controversial':
            posts = subreddit.controversial(time_filter=time_filter, limit=limit)
        else:
            posts = subreddit.hot(limit=limit)

        print(f"Collecting posts from r/{subreddit_name}...")

        for post in tqdm(posts, total=limit, desc=f"r/{subreddit_name}"):
            try:
                post_info = {
                    'post_id': post.id,
                    'subreddit': subreddit_name,
                    'title': post.title,
                    'selftext': post.selftext,
                    'author': str(post.author) if post.author else '[deleted]',
                    'created_utc': datetime.fromtimestamp(post.created_utc),
                    'score': post.score,
                    'upvote_ratio': post.upvote_ratio,
                    'num_comments': post.num_comments,
                    'is_locked': post.locked,
                    'is_archived': post.archived,
                    'over_18': post.over_18,
                    'spoiler': post.spoiler,
                    'stickied': post.stickied,
                    'permalink': post.permalink,
                    'url': post.url,
                    'link_flair_text': post.link_flair_text,
                }
                posts_data.append(post_info)
            except Exception as e:
                print(f"Error collecting post {post.id}: {e}")
                continue

        return pd.DataFrame(posts_data)

    def collect_comments(
        self,
        post_id: str,
        limit: int = None
    ) -> List[Dict]:
        """
        Collect all comments from a post.

        Args:
            post_id: Reddit post ID
            limit: Maximum number of comments to collect (None for all)

        Returns:
            List of comment dictionaries
        """
        if not self.reddit:
            raise ValueError("Reddit API not initialized. Please provide credentials.")

        submission = self.reddit.submission(id=post_id)
        submission.comments.replace_more(limit=limit)

        comments_data = []

        for comment in submission.comments.list():
            try:
                comment_info = {
                    'comment_id': comment.id,
                    'post_id': post_id,
                    'author': str(comment.author) if comment.author else '[deleted]',
                    'body': comment.body,
                    'created_utc': datetime.fromtimestamp(comment.created_utc),
                    'score': comment.score,
                    'is_submitter': comment.is_submitter,
                    'parent_id': comment.parent_id,
                    'depth': comment.depth,
                }
                comments_data.append(comment_info)
            except Exception as e:
                continue

        return comments_data

    def collect_dataset(
        self,
        subreddits: Optional[List[str]] = None,
        posts_per_subreddit: int = 1000,
        collect_comments: bool = True,
        max_comments_per_post: int = 100,
        output_dir: str = 'data/raw'
    ) -> tuple:
        """
        Collect a complete dataset from multiple subreddits.

        Args:
            subreddits: List of subreddit names (uses defaults if None)
            posts_per_subreddit: Number of posts to collect per subreddit
            collect_comments: Whether to collect comments for each post
            max_comments_per_post: Maximum comments per post
            output_dir: Directory to save the collected data

        Returns:
            Tuple of (posts_df, comments_df)
        """
        if not self.reddit:
            raise ValueError("Reddit API not initialized. Please provide credentials.")

        if subreddits is None:
            subreddits = self.DRAMA_SUBREDDITS

        all_posts = []
        all_comments = []

        for subreddit in subreddits:
            try:
                # Collect posts
                posts_df = self.collect_posts(
                    subreddit,
                    limit=posts_per_subreddit,
                    time_filter='all',
                    sort='top'
                )
                all_posts.append(posts_df)

                # Collect comments if requested
                if collect_comments:
                    print(f"\nCollecting comments for r/{subreddit} posts...")
                    for post_id in tqdm(posts_df['post_id'].tolist()[:max_comments_per_post]):
                        try:
                            comments = self.collect_comments(post_id, limit=0)
                            all_comments.extend(comments)
                            time.sleep(0.5)  # Rate limiting
                        except Exception as e:
                            print(f"Error collecting comments for {post_id}: {e}")
                            continue

                time.sleep(1)  # Rate limiting between subreddits

            except Exception as e:
                print(f"Error collecting from r/{subreddit}: {e}")
                continue

        # Combine all data
        posts_df = pd.concat(all_posts, ignore_index=True)
        comments_df = pd.DataFrame(all_comments) if all_comments else pd.DataFrame()

        # Save to disk
        os.makedirs(output_dir, exist_ok=True)
        posts_df.to_csv(f"{output_dir}/reddit_posts.csv", index=False)
        if not comments_df.empty:
            comments_df.to_csv(f"{output_dir}/reddit_comments.csv", index=False)

        print(f"\n✓ Collected {len(posts_df)} posts and {len(comments_df)} comments")
        print(f"✓ Locked posts: {posts_df['is_locked'].sum()}")
        print(f"✓ Non-locked posts: {(~posts_df['is_locked']).sum()}")

        return posts_df, comments_df


def main():
    """Example usage of the RedditDramaCollector."""
    collector = RedditDramaCollector()

    # Collect dataset
    posts_df, comments_df = collector.collect_dataset(
        posts_per_subreddit=500,
        collect_comments=True,
        max_comments_per_post=50
    )

    print("\nDataset collected successfully!")
    print(f"Posts shape: {posts_df.shape}")
    print(f"Comments shape: {comments_df.shape}")


if __name__ == "__main__":
    main()
