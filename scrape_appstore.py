import requests
import pandas as pd

# Urban Company: Home Services (India App Store).
# Note: the `app-store-scraper` package no longer works (Apple changed its API),
# so this uses Apple's public RSS review feed: 10 pages x 50 = 500 reviews max.
APP_ID = 1032480595
COUNTRY = 'in'

rows = []
for page in range(1, 11):
    url = (f'https://itunes.apple.com/{COUNTRY}/rss/customerreviews/'
           f'page={page}/id={APP_ID}/sortby=mostrecent/json')
    entries = requests.get(url, timeout=30).json()['feed'].get('entry', [])
    if isinstance(entries, dict):  # a single entry isn't wrapped in a list
        entries = [entries]
    if not entries:
        break
    for e in entries:
        rows.append({
            'userName': e['author']['name']['label'],
            'rating': int(e['im:rating']['label']),
            'title': e['title']['label'],
            'review': e['content']['label'],
            'date': e['updated']['label'],
            'version': e['im:version']['label'],
        })

df = pd.DataFrame(rows)
df.to_csv('appstore_reviews.csv', index=False)
print(f"Saved {len(df)} reviews")
