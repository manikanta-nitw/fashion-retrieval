"""Zero-shot structured attribute extraction using FashionCLIP.

For each indexed image, scores a vocabulary of (color, garment) pairs,
environments, and styles against the image embedding. Because each prompt
is short and simple ("a red tie"), CLIP scores it reliably - avoiding the
compositionality failure of long multi-attribute sentences.

Runs entirely from the already-computed image embeddings in the FAISS
index, so it needs no extra image passes and is fast even on CPU.

Usage:
    python -m indexer.extract_attributes
"""

import json

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from indexer.extract_features import embed_text

GARMENTS = [
    "shirt", "t-shirt", "tie", "dress", "suit", "blazer", "jacket",
    "coat", "raincoat", "jeans", "trousers", "skirt", "shorts", "sweater",
    "hoodie", "hat", "scarf", "boots", "sneakers", "heels", "handbag",
]

COLORS = [
    "red", "white", "black", "blue", "green", "yellow", "orange",
    "pink", "brown", "gray", "beige", "floral",
]

ENVIRONMENTS = [
    "office", "park", "street", "beach", "indoors", "studio", "restaurant",
]

STYLES = ["formal", "casual", "sporty", "elegant"]

# Scores above this are treated as "attribute present".
PAIR_THRESHOLD = 0.22
SCENE_THRESHOLD = 0.18


def _prompt_bank() -> tuple[list[str], list[dict]]:
    """Build all prompts plus parallel metadata describing each prompt."""
    prompts, meta = [], []
    for garment in GARMENTS:
        for color in COLORS:
            prompts.append(f"a photo of a {color} {garment}")
            meta.append({"kind": "pair", "color": color, "garment": garment})
    for env in ENVIRONMENTS:
        prompts.append(f"a photo taken in a {env}")
        meta.append({"kind": "environment", "value": env})
    for style in STYLES:
        prompts.append(f"a photo of a person in {style} clothing")
        meta.append({"kind": "style", "value": style})
    return prompts, meta


def extract() -> None:
    index = faiss.read_index(str(config.INDEX_PATH))
    metadata = pd.read_parquet(config.METADATA_PATH)

    image_embs = index.reconstruct_n(0, index.ntotal)  # (N, D), normalized

    prompts, meta = _prompt_bank()
    print(f"Embedding {len(prompts)} attribute prompts ...")
    text_embs = np.vstack(
        [embed_text(p) for p in tqdm(prompts, desc="Prompts")]
    )  # (P, D), normalized

    # Cosine similarity between every image and every prompt.
    sims = image_embs @ text_embs.T  # (N, P)

    records = []
    for i in range(sims.shape[0]):
        garments, environment, style = [], None, None
        best_env, best_style = -1.0, -1.0
        for j, m in enumerate(meta):
            score = float(sims[i, j])
            if m["kind"] == "pair" and score >= PAIR_THRESHOLD:
                garments.append(
                    {"type": m["garment"], "color": m["color"], "score": round(score, 4)}
                )
            elif m["kind"] == "environment" and score >= SCENE_THRESHOLD and score > best_env:
                best_env, environment = score, m["value"]
            elif m["kind"] == "style" and score > best_style:
                best_style, style = score, m["value"]

        # Keep only the top-scoring color per garment type.
        best_by_type: dict[str, dict] = {}
        for g in garments:
            if g["type"] not in best_by_type or g["score"] > best_by_type[g["type"]]["score"]:
                best_by_type[g["type"]] = g

        records.append(
            json.dumps(
                {
                    "garments": sorted(
                        best_by_type.values(), key=lambda g: -g["score"]
                    )[:6],
                    "environment": environment,
                    "style": style,
                }
            )
        )

    metadata["attributes"] = records
    metadata.to_parquet(config.METADATA_PATH)
    print(f"Wrote attributes for {len(metadata)} images to {config.METADATA_PATH}")


if __name__ == "__main__":
    extract()