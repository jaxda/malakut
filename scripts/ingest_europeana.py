"""
Europeana → CLIP → Supabase
Kullanım: python ingest_europeana.py --limit 500
"""

from dotenv import load_dotenv
load_dotenv(dotenv_path="../.env")
import os, sys, time, argparse, requests
sys.stdout.reconfigure(encoding="utf-8")
from io import BytesIO
from PIL import Image
import open_clip, torch
from supabase import create_client

API_KEY = os.environ["EUROPEANA_API_KEY"]
SEARCH  = "https://api.europeana.eu/record/v2/search.json"
QUERIES = [
    "figure painting",
    "portrait",
    "human body art",
    "dance painting",
    "gesture drawing",
    "nude painting",
    "religious painting",
    "mythological painting",
    "renaissance portrait",
    "baroque painting",
]

client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
model.eval()

def encode_url(url: str):
    resp = requests.get(url, timeout=15)
    img  = Image.open(BytesIO(resp.content)).convert("RGB")
    t    = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_image(t)
        emb /= emb.norm(dim=-1, keepdim=True)
    return emb[0].tolist()

def fetch_page(query: str, start: int, rows: int = 100):
    r = requests.get(SEARCH, params={
        "wskey":       API_KEY,
        "query":       f"TYPE:IMAGE {query}",
        "qf":          "MIME_TYPE:image/jpeg",
        "profile":     "rich",
        "rows":        rows,
        "start":       start,
        "reusability": "open",
    })
    return r.json().get("items", [])

def _process_item(item: dict):
    """Item'dan batch kaydı döndürür; atlanacaksa None."""
    img_url = (item.get("edmIsShownBy") or [None])[0]
    if not img_url:
        return None
    embedding = encode_url(img_url)
    return {
        "source":     "europeana",
        "source_url": (item.get("guid") or item.get("id")),
        "url":        img_url,
        "image_url":  img_url,
        "title":      (item.get("title") or [None])[0],
        "creator":    (item.get("dcCreator") or [None])[0],
        "date_str":   (item.get("year") or [None])[0],
        "embedding":  embedding,
    }

BATCH_SIZE = 20

def _ingest_page(items: list, q_limit: int, q_done: int, batch: list, total: int, limit: int):
    for item in items:
        if q_done >= q_limit:
            break
        try:
            record = _process_item(item)
            if record is None:
                continue
            batch.append(record)
            q_done += 1
            total  += 1
        except Exception as e:
            print(f"  ✗ {item.get('id')}: {e}")
        if len(batch) >= BATCH_SIZE:
            client.table("images").upsert(batch, on_conflict="source,source_url").execute()
            print(f"  ✓ toplam {total}/{limit} upsert edildi")
            batch.clear()
            time.sleep(0.3)
    return q_done, total

def run(limit: int):
    PER_QUERY = 200
    total, batch = 0, []

    for query in QUERIES:
        if total >= limit:
            break
        q_limit = min(PER_QUERY, limit - total)
        q_done, start = 0, 1
        print(f"\n[{query}] — en fazla {q_limit} görsel")

        while q_done < q_limit:
            items = fetch_page(query, start, rows=min(100, q_limit - q_done))
            if not items:
                break
            q_done, total = _ingest_page(items, q_limit, q_done, batch, total, limit)
            start += 100
            time.sleep(0.5)

    if batch:
        client.table("images").upsert(batch, on_conflict="source,source_url").execute()

    print(f"\nTamamlandı. Toplam: {total}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    run(ap.parse_args().limit)
