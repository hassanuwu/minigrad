"""Download a small starter set of famous public-domain paintings from Wikimedia Commons.

Saves each painting to paintings/<label>/original.jpg so you can also drop in your own
photos under paintings/<label>/ (or add new painting folders) and re-run feature extraction.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

PAINTINGS_DIR = Path("paintings")
USER_AGENT = "my-micrograd-paintings/1.0 (educational project)"

# Maps folder label -> Wikipedia article title (used to fetch the canonical lead image)
FAMOUS_PAINTINGS = {
    "Mona Lisa": "Mona Lisa",
    "The Starry Night": "The Starry Night",
    "The Scream": "The Scream",
    "Girl with a Pearl Earring": "Girl with a Pearl Earring",
    "The Great Wave off Kanagawa": "The Great Wave off Kanagawa",
    "American Gothic": "American Gothic",
    "The Creation of Adam": "The Creation of Adam",
    "Nighthawks": "Nighthawks (Hopper)",
}


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_lead_image_url(article_title, width=640):
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": article_title,
            "prop": "pageimages",
            "piprop": "thumbnail",
            "pithumbsize": str(width),
            "format": "json",
            "redirects": "1",
        }
    )
    data = fetch_json(f"https://en.wikipedia.org/w/api.php?{params}")
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        thumb = page.get("thumbnail", {})
        if "source" in thumb:
            return thumb["source"]
    raise RuntimeError(f"No lead image found for Wikipedia article: {article_title}")


def download_file(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())


def slugify(name):
    return name.lower().replace(" ", "_")


def main():
    PAINTINGS_DIR.mkdir(exist_ok=True)
    saved = 0
    for label, article in FAMOUS_PAINTINGS.items():
        folder = PAINTINGS_DIR / slugify(label)
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / "original.jpg"
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"[skip] {label} -> {dest}")
            saved += 1
            continue
        try:
            url = get_lead_image_url(article)
            download_file(url, dest)
            print(f"[ok]   {label} ({dest.stat().st_size // 1024} KB) -> {dest}")
            saved += 1
        except Exception as exc:
            print(f"[fail] {label}: {exc}")
    print(f"\nReady: {saved}/{len(FAMOUS_PAINTINGS)} paintings in {PAINTINGS_DIR}/")


if __name__ == "__main__":
    main()
