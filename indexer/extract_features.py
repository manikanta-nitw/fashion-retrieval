"""Image embedding extraction using a fashion-tuned CLIP model.

Loads the CLIP model once and exposes helpers to embed images (for
indexing) and text (for querying). Embeddings are L2-normalized so that
inner-product search in FAISS is equivalent to cosine similarity.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import config


@lru_cache(maxsize=1)
def _load_model() -> tuple[CLIPModel, CLIPProcessor, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    return model, processor, device


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _to_tensor(features) -> torch.Tensor:
    """Handle transformers v5, where get_image_features/get_text_features
    return a model-output object instead of a raw tensor."""
    if isinstance(features, torch.Tensor):
        return features
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(features, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"Unexpected feature output type: {type(features)}")


@torch.no_grad()
def embed_images(image_paths: list[Path]) -> np.ndarray:
    """Embed a batch of images. Returns (N, D) float32, L2-normalized."""
    model, processor, device = _load_model()
    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = processor(images=images, return_tensors="pt").to(device)
    features = _to_tensor(model.get_image_features(**inputs))
    return _normalize(features.cpu().numpy().astype("float32"))


@torch.no_grad()
def embed_text(query: str) -> np.ndarray:
    """Embed a text query. Returns (1, D) float32, L2-normalized."""
    model, processor, device = _load_model()
    inputs = processor(
        text=[query], return_tensors="pt", padding=True, truncation=True
    ).to(device)
    features = _to_tensor(model.get_text_features(**inputs))
    return _normalize(features.cpu().numpy().astype("float32"))