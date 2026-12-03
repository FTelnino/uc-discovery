import os

import pandas as pd

play = pd.read_csv('playstore_reviews.csv')
apple = pd.read_csv('appstore_reviews.csv')

play = play.rename(columns={'content': 'text', 'score': 'rating'})[['text', 'rating']]
play['source'] = 'Play Store'
apple = apple.rename(columns={'review': 'text'})[['text', 'rating']]
apple['source'] = 'App Store'

parts = [play, apple]

# YouTube comments have no rating; keep their per-video source ("YouTube: <title> (<url>)")
if os.path.exists('youtube_comments.csv'):
    youtube = pd.read_csv('youtube_comments.csv')[['text', 'source']]
    youtube['rating'] = pd.NA
    parts.append(youtube)
else:
    youtube = None
    print('Note: youtube_comments.csv not found (run scrape_youtube.py first); skipping YouTube.')

combined = pd.concat(parts, ignore_index=True)[['text', 'rating', 'source']]
combined = combined.dropna(subset=['text'])
combined['rating'] = combined['rating'].astype('Int64')  # allows blank ratings for YouTube

combined.to_csv('all_reviews.csv', index=False)

# Only app-store rows have ratings, so YouTube rows are never included here
negative = combined[combined['rating'].isin([1, 2])]
negative.to_csv('negative_reviews.csv', index=False)

counts = combined['source'].where(~combined['source'].str.startswith('YouTube'), 'YouTube').value_counts()
print(f"all_reviews.csv: {len(combined)} rows ({', '.join(f'{n} {s}' for s, n in counts.items())})")
print(f"negative_reviews.csv: {len(negative)} rows (rating 1 or 2, app stores only)")
