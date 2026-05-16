import os
from supabase import create_client

_client = None

def _get_client():
    global _client
    if _client is None:
        url = os.environ["SUPABASE_URL"]
        key = os.environ["SUPABASE_KEY"]
        _client = create_client(url, key)
    return _client

def search(embedding: list[float], filters: dict, limit: int = 24) -> list[dict]:
    """
    pgvector ile cosine similarity arama.
    filters: {"period": "Renaissance", "medium": "painting", ...}  — hepsi opsiyonel
    """
    client = _get_client()

    # Filtre parametrelerini sözlüğe yaz (None olanlar görmezden gelinir)
    params = {
        "query_embedding": embedding,
        "match_count":     limit,
        "filter_period":   filters.get("period"),
        "filter_medium":   filters.get("medium"),
        "filter_atmosphere": filters.get("atmosphere"),
    }

    response = client.rpc("search_images", params).execute()
    return response.data or []
