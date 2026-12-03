"""Search Reddit for Urban Company posts and comments in Indian city subreddits.

Setup (one-time):
  1. Create a "script" app at https://www.reddit.com/prefs/apps
  2. Export its credentials:
       export REDDIT_CLIENT_ID="..."       # string under the app name
       export REDDIT_CLIENT_SECRET="..."
  3. python3 scrape_reddit.py

Output: reddit_data.csv with columns text, source, score
"""
import os
import sys

import pandas as pd
import praw

SUBREDDITS = ['india', 'bangalore', 'delhi', 'mumbai', 'pune']
QUERY = '"urban company"'
POSTS_PER_SUBREDDIT = 100  # Reddit search returns at most ~250 per query

client_id = os.environ.get('REDDIT_CLIENT_ID')
client_secret = os.environ.get('REDDIT_CLIENT_SECRET')
if not client_id or not client_secret:
    sys.exit('Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET first (see top of file).')

reddit = praw.Reddit(
    client_id=client_id,
    client_secret=client_secret,
    user_agent='python:uc-discovery-research:v0.1',
)
reddit.read_only = True

rows = []
seen = set()
for sub in SUBREDDITS:
    print(f'Searching r/{sub}...')
    for post in reddit.subreddit(sub).search(QUERY, sort='relevance', limit=POSTS_PER_SUBREDDIT):
        if post.id in seen:
            continue
        seen.add(post.id)
        rows.append({
            'text': f'{post.title}\n\n{post.selftext}'.strip(),
            'source': f'r/{sub} post',
            'score': post.score,
        })

        post.comments.replace_more(limit=0)  # skip "load more comments" stubs
        for comment in post.comments.list():
            if comment.body in ('[deleted]', '[removed]'):
                continue
            rows.append({
                'text': comment.body,
                'source': f'r/{sub} comment',
                'score': comment.score,
            })

df = pd.DataFrame(rows, columns=['text', 'source', 'score'])
df.to_csv('reddit_data.csv', index=False)
print(f"Saved {len(df)} rows ({(df['source'].str.endswith('post')).sum()} posts, "
      f"{(df['source'].str.endswith('comment')).sum()} comments)")
