
import hashlib
import re
from datetime import datetime, timezone

import scrapy
from scrapy.exceptions import CloseSpider
from w3lib.html import remove_tags

TARGET_ARTICLES = 500
MIN_WORDS = 120

RSS_FEEDS = {
    "BBC World": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC US Canada": "https://feeds.bbci.co.uk/news/world/us_and_canada/rss.xml",
    "BBC Business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "BBC Technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "BBC Science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "NPR News": "https://feeds.npr.org/1001/rss.xml",
    "NPR World": "https://feeds.npr.org/1004/rss.xml",
    "NPR Business": "https://feeds.npr.org/1006/rss.xml",
    "NPR Technology": "https://feeds.npr.org/1019/rss.xml",
    "NPR Science": "https://feeds.npr.org/1007/rss.xml",
    "AP Top News": "https://apnews.com/hub/ap-top-news?output=rss",
    "AP World": "https://apnews.com/hub/world-news?output=rss",
    "AP Business": "https://apnews.com/hub/business?output=rss",
    "AP Technology": "https://apnews.com/hub/technology?output=rss",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "The Guardian World": "https://www.theguardian.com/world/rss",
    "The Guardian US": "https://www.theguardian.com/us-news/rss",
    "The Guardian Business": "https://www.theguardian.com/business/rss",
    "The Guardian Technology": "https://www.theguardian.com/technology/rss",
    "The Verge": "https://www.theverge.com/rss/index.xml",
    "Ars Technica": "https://feeds.arstechnica.com/arstechnica/index",
    "TechCrunch": "https://techcrunch.com/feed/",
    "ABC News": "https://abcnews.go.com/abcnews/topstories",
    "CBS News": "https://www.cbsnews.com/latest/rss/main",
    "NBC News": "https://feeds.nbcnews.com/nbcnews/public/news",
    "NASA Breaking News": "https://www.nasa.gov/news-release/feed/",
    "ScienceDaily Top": "https://www.sciencedaily.com/rss/top.xml",
}


def clean_text(text):
    # Strip HTML tags, normalize whitespace, and remove common boilerplate.
    text = remove_tags(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    boilerplate_patterns = [
        r"Sign up for.*?newsletter.*?$",
        r"Copyright \d{4}.*?$",
        r"All rights reserved\.?$",
        r"This story has been updated.*?$",
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return text.strip()


class NewsRssSpider(scrapy.Spider):
    name = "news_rss_spider"
    custom_settings = {
        "USER_AGENT": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        ),
        "ROBOTSTXT_OBEY": True,
        "DOWNLOAD_DELAY": 0.25,
        "CONCURRENT_REQUESTS": 12,
        "LOG_LEVEL": "INFO",
    }

    def __init__(self, target_articles=TARGET_ARTICLES, min_words=MIN_WORDS, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_articles = int(target_articles)
        self.min_words = int(min_words)
        self.article_count = 0
        self.seen_text_hashes = set()

    async def start(self):
        for source, url in RSS_FEEDS.items():
            yield scrapy.Request(url, callback=self.parse_feed, meta={"source": source})

    def parse_feed(self, response):
        source = response.meta["source"]
        entries = response.xpath("//*[local-name()='item'] | //*[local-name()='entry']")

        for entry in entries:
            title = clean_text(" ".join(entry.xpath("./*[local-name()='title']//text()").getall()))
            article_url = entry.xpath("string(./*[local-name()='link']/@href)").get()
            if not article_url:
                article_url = entry.xpath("string(./*[local-name()='link'])").get()
            article_url = response.urljoin(clean_text(article_url))

            published = clean_text(
                " ".join(
                    entry.xpath(
                        "./*[local-name()='pubDate']//text() | ./*[local-name()='published']//text() | ./*[local-name()='updated']//text()"
                    ).getall()
                )
            )
            summary = clean_text(
                " ".join(
                    entry.xpath(
                        "./*[local-name()='description']//text() | ./*[local-name()='summary']//text()"
                    ).getall()
                )
            )

            if article_url:
                yield scrapy.Request(
                    article_url,
                    callback=self.parse_article,
                    meta={
                        "source": source,
                        "title": title,
                        "published": published,
                        "summary": summary,
                    },
                )

    def parse_article(self, response):
        paragraph_nodes = response.xpath("//article//p | //main//p | //p")
        paragraphs = []
        for node in paragraph_nodes:
            paragraph = clean_text(" ".join(node.xpath(".//text()").getall()))
            if len(paragraph.split()) >= 8:
                paragraphs.append(paragraph)

        text = clean_text(" ".join(paragraphs))
        word_count = len(text.split())
        if word_count < self.min_words:
            return

        text_hash = hashlib.sha256(text[:4000].encode("utf-8")).hexdigest()
        if text_hash in self.seen_text_hashes:
            return
        self.seen_text_hashes.add(text_hash)

        self.article_count += 1
        yield {
            "article_id": f"news_{self.article_count:04d}",
            "title": response.meta.get("title") or clean_text(response.css("title::text").get("")),
            "source": response.meta.get("source", ""),
            "url": response.url,
            "published": response.meta.get("published", ""),
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "word_count": word_count,
            "summary": response.meta.get("summary", ""),
            "text": text,
        }

        if self.article_count >= self.target_articles:
            raise CloseSpider(f"Reached target of {self.target_articles} articles")
