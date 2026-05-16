"""
Wikimedia Commons → CLIP → Supabase
Kullanım: python ingest_wikimedia.py --limit 500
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
API = "https://commons.wikimedia.org/w/api.php"
CATEGORIES = [
    "Paintings of human figures",
    "Figure drawings",
    "Portrait paintings",
    "Dance in art",
    "Gestures in art",
    "Nude paintings",
    "Seated figures in art",
    "Standing figures in art",
    "Reclining figures in art",
    "Hands in art",
    "Feet in art",
    "Faces in art",
    "Couples in art",
    "Groups of people in art",
    "Running figures in art",
    "Fighting in art",
    "Embracing couples in art",
    "Kneeling figures in art",
    "Sleeping figures in art",
    "Mourning in art",
    "Religious paintings",
    "Mythological paintings",
    "Oil paintings",
    "Watercolor paintings",
    "Charcoal drawings",
    "Ink drawings",
    "Renaissance paintings",
    "Baroque paintings",
    "Impressionist paintings",
]

client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
model.eval()

# --- helpers ---
def encode_url(image_url: str):
    resp = requests.get(image_url, timeout=15,
                        headers={"User-Agent": "malakut-ingest/1.0"})
    img  = Image.open(BytesIO(resp.content)).convert("RGB")
    t    = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        emb = model.encode_image(t)
        emb /= emb.norm(dim=-1, keepdim=True)
    return emb[0].tolist()

def _page_jpeg(page: dict):
    """Sayfadan (title, url) döndürür; JPEG değilse None."""
    infos = page.get("imageinfo", [])
    if not infos:
        return None
    url = infos[0].get("thumburl") or infos[0].get("url", "")
    ext = url.rsplit(".", 1)[-1].lower() if "." in url else ""
    return (page.get("title", ""), url) if ext in ("jpg", "jpeg") else None

def _fetch_page(params: dict):
    """API'ye istek atar; 429'da backoff uygular. Başarısızsa None döner."""
    for attempt in range(4):
        try:
            resp = requests.get(API, params=params,
                                headers={"User-Agent": "malakut-ingest/1.0"},
                                timeout=30)
            if resp.status_code == 429:
                wait = 10 * (2 ** attempt)
                print(f"  429 rate-limit, {wait}s bekleniyor…")
                time.sleep(wait)
                continue
            return resp.json()
        except Exception as e:
            print(f"  ✗ API hatası ({attempt+1}/4): {e}")
            time.sleep(5)
    print("  Kategori atlanıyor (max retry).")
    return None

def _cat_sources(category: str):
    """Kategori + ilk kat alt-kategorileri döndürür (max 20 subcat)."""
    yield category
    data = _fetch_page({
        "action":   "query",
        "list":     "categorymembers",
        "cmtitle":  f"Category:{category}",
        "cmtype":   "subcat",
        "cmlimit":  "20",
        "format":   "json",
    })
    if not data:
        return
    for item in data.get("query", {}).get("categorymembers", []):
        yield item["title"].removeprefix("Category:")

def _files_in_cat(cat_name: str):
    """Bir kategorinin doğrudan JPEG dosyalarını döndürür."""
    params = {
        "action":     "query",
        "generator":  "categorymembers",
        "gcmtitle":   f"Category:{cat_name}",
        "gcmtype":    "file",
        "gcmlimit":   "50",
        "prop":       "imageinfo",
        "iiprop":     "url|size",
        "iiurlwidth": "800",
        "format":     "json",
    }
    while True:
        data = _fetch_page(params)
        if not data:
            break
        for page in data.get("query", {}).get("pages", {}).values():
            result = _page_jpeg(page)
            if result:
                yield result
        cont = data.get("continue", {})
        if not cont:
            break
        params.update(cont)
        time.sleep(1.5)

def iter_category(category: str, limit: int):
    """Kategori ve alt-kategorilerindeki JPEG dosyalarını döndürür."""
    seen = 0
    for src in _cat_sources(category):
        if seen >= limit:
            return
        for result in _files_in_cat(src):
            yield result
            seen += 1
            if seen >= limit:
                return
        time.sleep(1)

# --- main ---
def run(limit: int):
    per_cat   = max(1, limit // len(CATEGORIES))
    batch, BATCH_SIZE = [], 20
    total_done = 0

    for category in CATEGORIES:
        remaining = limit - total_done
        if remaining <= 0:
            break
        cat_limit = min(per_cat, remaining)
        print(f"\n[{category}] — en fazla {cat_limit} görsel")

        for title, img_url in iter_category(category, cat_limit):
            try:
                embedding = encode_url(img_url)
                clean_title = title.removeprefix("File:").rsplit(".", 1)[0]
                source_url  = (
                    "https://commons.wikimedia.org/wiki/"
                    + title.replace(" ", "_")
                )
                batch.append({
                    "source":     "wikimedia",
                    "source_url": source_url,
                    "url":        img_url,
                    "image_url":  img_url,
                    "title":      clean_title,
                    "creator":    None,
                    "date_str":   None,
                    "embedding":  embedding,
                })
                total_done += 1

                if len(batch) >= BATCH_SIZE:
                    client.table("images").upsert(
                        batch, on_conflict="source,source_url"
                    ).execute()
                    print(f"  ✓ toplam {total_done}/{limit} upsert edildi")
                    batch.clear()
                    time.sleep(0.3)

            except Exception as e:
                print(f"  ✗ {title}: {e}")

        time.sleep(3)  # kategoriler arası rate-limit önleme

    if batch:
        client.table("images").upsert(
            batch, on_conflict="source,source_url"
        ).execute()

    print(f"\nTamamlandı. Toplam: {total_done}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    run(ap.parse_args().limit)
