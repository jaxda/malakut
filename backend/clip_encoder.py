from PIL import Image
import torch
import open_clip

# Model bir kere yüklenir, her istekte yeniden yüklenmez
_model, _preprocess, _tokenizer = None, None, None

def _load():
    global _model, _preprocess, _tokenizer
    if _model is None:
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        _model.eval()
    return _model, _preprocess

def encode_image(file_obj) -> list[float]:
    """Dosya nesnesini 512 boyutlu CLIP vektörüne çevirir."""
    model, preprocess = _load()
    image  = Image.open(file_obj).convert("RGB")
    tensor = preprocess(image).unsqueeze(0)  # [1, 3, 224, 224]
    with torch.no_grad():
        embedding = model.encode_image(tensor)
        embedding /= embedding.norm(dim=-1, keepdim=True)   # normalize
    return embedding[0].tolist()
