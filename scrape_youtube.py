"""Collect YouTube comments on Urban Company review/complaint videos.

Uses the YouTube Data API v3. Get a key at https://console.cloud.google.com/
(enable "YouTube Data API v3", then Credentials -> Create API key).

Quota cost per run: ~200 units for the 2 searches + ~1 per video for comments,
well under the free 10,000/day.

Output: youtube_comments.csv with columns text, source
"""
import sys
from getpass import getpass

import pandas as pd
import requests

QUERIES = ['urban company review india', 'urban company complaint india']
VIDEOS_PER_QUERY = 20
COMMENTS_PER_VIDEO = 100
API = 'https://www.googleapis.com/youtube/v3'


def api_get(endpoint, params):
    resp = requests.get(f'{API}/{endpoint}', params={**params, 'key': API_KEY}, timeout=30)
    data = resp.json()
    if 'error' in data:
        err = data['error']
        reason = err.get('errors', [{}])[0].get('reason', '')
        raise RuntimeError(f"{err.get('code')} {reason}: {err.get('message')}")
    return data


API_KEY = getpass('YouTube Data API key (hidden): ').strip()
if not API_KEY:
    sys.exit('No API key entered.')

# 1. Search for videos (a video can appear in both searches; keep it once)
videos = {}
for query in QUERIES:
    try:
        data = api_get('search', {
            'part': 'snippet', 'q': query, 'type': 'video',
            'maxResults': VIDEOS_PER_QUERY, 'regionCode': 'IN',
        })
    except RuntimeError as e:
        sys.exit(f'Search failed for "{query}": {e}')
    for item in data.get('items', []):
        videos.setdefault(item['id']['videoId'], item['snippet']['title'])
    print(f'"{query}": {len(data.get("items", []))} videos')

# 2. Pull top-level comments for each video
rows = []
skipped = 0
for video_id, title in videos.items():
    try:
        data = api_get('commentThreads', {
            'part': 'snippet', 'videoId': video_id, 'maxResults': COMMENTS_PER_VIDEO,
            'order': 'relevance', 'textFormat': 'plainText',
        })
    except RuntimeError as e:
        if 'commentsDisabled' in str(e) or 'videoNotFound' in str(e):
            skipped += 1
            continue
        sys.exit(f'Comments failed for {video_id}: {e}')
    for item in data.get('items', []):
        text = item['snippet']['topLevelComment']['snippet']['textDisplay'].strip()
        if text:
            rows.append({
                'text': text,
                'source': f'YouTube: {title} (https://youtu.be/{video_id})',
            })

df = pd.DataFrame(rows, columns=['text', 'source'])
df.to_csv('youtube_comments.csv', index=False)
print(f'Saved {len(df)} comments from {len(videos) - skipped} videos '
      f'({skipped} skipped: comments disabled or video unavailable)')
