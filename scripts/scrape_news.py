"""Scrape ~500 recent news articles from public RSS feeds into data/news_articles.csv.

Usage (from the repo root):
    python scripts/scrape_news.py --target 500
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPIDER_PATH = ROOT / "scrapy_news_spider.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=500, help="number of articles to collect")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    raw_path = DATA_DIR / "news_articles_scrapy.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    # Run Scrapy in a subprocess so it works from notebooks and scripts alike.
    subprocess.run(
        [sys.executable, "-m", "scrapy", "runspider", str(SPIDER_PATH),
         "-a", f"target_articles={args.target}", "-O", str(raw_path)],
        check=True,
    )

    news_df = pd.read_json(raw_path, lines=True).drop_duplicates(subset=["url"]).reset_index(drop=True)
    news_df.to_csv(DATA_DIR / "news_articles.csv", index=False)
    news_df.to_json(DATA_DIR / "news_articles.jsonl", orient="records", lines=True, force_ascii=False)
    print(f"Scraped {len(news_df)} articles -> {DATA_DIR / 'news_articles.csv'}")


if __name__ == "__main__":
    main()
