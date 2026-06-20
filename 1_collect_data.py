import os
import time
import csv
import requests
from bs4 import BeautifulSoup

OUTPUT = "data/wsb_raw.csv"
BASE_URL = "https://old.reddit.com/r/wallstreetbets"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; takemeter/1.0)"}
TARGET = 500


def fetch_posts(after=None):
    url = BASE_URL + ("?after=" + after if after else "")
    r = requests.get(url, headers=HEADERS, timeout=10)
    r.raise_for_status()
    return r.text


def parse_posts(html):
    soup = BeautifulSoup(html, "html.parser")
    posts = []
    for thing in soup.select("div.thing"):
        title_el = thing.select_one("a.title")
        if not title_el:
            continue
        title = title_el.get_text(strip=True)
        flair_el = thing.select_one("span.linkflairlabel")
        flair = flair_el.get_text(strip=True) if flair_el else ""
        link = thing.get("data-permalink", "")
        post_id = thing.get("data-fullname", "")
        posts.append({
            "id": post_id,
            "title": title,
            "text": title,
            "flair": flair,
            "url": "https://reddit.com" + link,
            "label": "",
        })
    next_btn = soup.select_one("span.next-button a")
    after = next_btn["href"].split("after=")[-1] if next_btn else None
    return posts, after


def collect():
    os.makedirs("data", exist_ok=True)
    all_posts = []
    after = None
    seen = set()

    while len(all_posts) < TARGET:
        try:
            html = fetch_posts(after)
            posts, after = parse_posts(html)
        except Exception as e:
            print(f"Error: {e}")
            break

        for p in posts:
            if p["id"] not in seen and len(p["text"]) > 20:
                seen.add(p["id"])
                all_posts.append(p)

        print(f"  Collected {len(all_posts)} posts...")
        if not after:
            break
        time.sleep(2)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "title", "text", "flair", "url", "label"])
        writer.writeheader()
        writer.writerows(all_posts)

    print(f"Saved {len(all_posts)} posts to {OUTPUT}")


if __name__ == "__main__":
    collect()
