"""
Met Museum → CLIP → Supabase
Kullanım: python ingest_met.py --limit 500
"""

from dotenv import load_dotenv
load_dotenv(dotenv_path="../.env")
import os, sys, time, argparse, requests
sys.stdout.reconfigure(encoding="utf-8")
from io import BytesIO
from PIL import Image
import open_clip, torch
from supabase import create_client

# --- setup ---
MET_SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1/search"
MET_OBJECT = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{}"
QUERIES = [
    "figure",
    "portrait",
    "nude",
    "dance",
    "gesture",
    "religious",
    "mythology",
    "renaissance",
    "baroque",
    "body",
]

client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
model.eval()

# --- helpers ---
def encode_url(image_url: str):
    resp = requests.get(image_url, timeout=15)
    img  = Image.open(BytesIO(resp.content)).convert("RGB")
    t    = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_image(t)
        emb /= emb.norm(dim=-1, keepdim=True)
    return emb[0].tolist()

PERIOD_MAP = {
    range(1300, 1600): "Renaissance",
    range(1600, 1800): "Baroque",
    range(1800, 1900): "Modern",
    range(1900, 2100): "Contemporary",
}

def guess_period(date_str: str) -> str:
    try:
        year = int("".join(filter(str.isdigit, date_str))[:4])
        for rng, label in PERIOD_MAP.items():
            if year in rng:
                return label
    except Exception:
        pass
    return "Ancient"

# --- main ---
BATCH_SIZE = 20
PER_QUERY  = 100

def _process_object(obj_id: int, batch: list, total: int, limit: int):
    obj     = requests.get(MET_OBJECT.format(obj_id)).json()
    img_url = obj.get("primaryImageSmall") or obj.get("primaryImage")
    if not img_url:
        return total
    batch.append({
        "source":     "met",
        "source_url": obj.get("objectURL"),
        "url":        img_url,
        "image_url":  img_url,
        "title":      obj.get("title"),
        "creator":    obj.get("artistDisplayName"),
        "date_str":   obj.get("objectDate"),
        "medium":     obj.get("medium", "").split(",")[0].lower() or None,
        "period":     guess_period(obj.get("objectDate", "")),
        "embedding":  encode_url(img_url),
    })
    total += 1
    if len(batch) >= BATCH_SIZE:
        client.table("images").upsert(batch, on_conflict="source,source_url").execute()
        print(f"  ✓ toplam {total}/{limit} upsert edildi")
        batch.clear()
        time.sleep(0.3)
    return total

def run(limit: int):
    total, batch = 0, []

    for query in QUERIES:
        if total >= limit:
            break
        q_limit = min(PER_QUERY, limit - total)
        print(f"\n[{query}] — en fazla {q_limit} görsel")

        try:
            ids = requests.get(MET_SEARCH, params={
                "hasImages": True, "q": query
            }, timeout=20).json().get("objectIDs", [])[:q_limit]
        except Exception as e:
            print(f"  ✗ arama hatası, sorgu atlanıyor: {e}")
            continue

        for obj_id in ids:
            if total >= limit:
                break
            try:
                total = _process_object(obj_id, batch, total, limit)
            except Exception as e:
                print(f"  ✗ {obj_id}: {e}")

    if batch:
        client.table("images").upsert(batch, on_conflict="source,source_url").execute()

    print(f"\nTamamlandı. Toplam: {total}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    run(ap.parse_args().limit)
