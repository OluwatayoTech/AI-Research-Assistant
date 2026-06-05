# modules/favourites.py
import json
from pathlib import Path
import datetime

FAVOURITES_FILE = Path(__file__).resolve().parent.parent / "favourites.json"

def load_favourites():
    if FAVOURITES_FILE.exists():
        with open(FAVOURITES_FILE, "r") as f:
            return json.load(f)
    return []

def save_favourite(query, summary, citations, mode):
    favs = load_favourites()
    if any(f["query"] == query for f in favs):
        return False
    favs.append({
        "query": query,
        "summary": summary,
        "citations": citations,
        "mode": mode,
        "saved_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    with open(FAVOURITES_FILE, "w") as f:
        json.dump(favs, f, indent=2)
    return True

def delete_favourite(query):
    favs = load_favourites()
    favs = [f for f in favs if f["query"] != query]
    with open(FAVOURITES_FILE, "w") as f:
        json.dump(favs, f, indent=2)