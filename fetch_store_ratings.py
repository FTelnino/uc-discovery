"""Fetch store-wide rating stats (all ratings, not just written reviews) for bias correction.

Saves store_ratings.json, used by app.py to reweight the review sample so its star mix
matches the full population of people who rated the app.
"""
import json
from datetime import date

import requests
from google_play_scraper import app

play = app('com.urbanclap.urbanclap', lang='en', country='in')
apple = requests.get('https://itunes.apple.com/lookup?id=1032480595&country=in', timeout=30).json()['results'][0]

out = {
    'fetched': date.today().isoformat(),
    'play_store': {
        'average': play['score'],
        'ratings': play['ratings'],
        'written_reviews': play['reviews'],
        'histogram': dict(zip(['1', '2', '3', '4', '5'], play['histogram'])),  # 1★..5★ counts
        'installs': play.get('realInstalls'),
    },
    # Apple's public API gives only the average and count, no star histogram
    'app_store': {
        'average': apple['averageUserRating'],
        'ratings': apple['userRatingCount'],
    },
}
with open('store_ratings.json', 'w') as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
