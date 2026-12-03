from google_play_scraper import reviews, Sort
import pandas as pd

result, _ = reviews(
    'com.urbanclap.urbanclap',
    lang='en',
    country='in',
    sort=Sort.NEWEST,
    count=500
)

df = pd.DataFrame(result)[['userName', 'score', 'content', 'at']]
df.to_csv('playstore_reviews.csv', index=False)
print(f"Saved {len(df)} reviews")
