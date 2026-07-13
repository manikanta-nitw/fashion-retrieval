"""Build the FAISS index over all dataset images.

Usage:
    python -m indexer.build_index

Scans config.IMAGES_DIR, embeds every image with FashionCLIP, and writes:
  - artifacts/index.faiss       (vector index, inner product == cosine)
  - artifacts/metadata.parquet  (row i -> image path, so FAISS ids map back)
"""

from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from indexer.extract_features import embed_images


def discover_images(images_dir: Path) -> list[Path]:
    paths = sorted(
        p for p in images_dir.rglob("*")
        if p.suffix.lower() in config.IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(
            f"No images found in {images_dir}. "
            "Place your dataset images there first."
        )
    return paths


def main() -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    image_paths = discover_images(config.IMAGES_DIR)
    print(f"Indexing {len(image_paths)} images from {config.IMAGES_DIR}")

    embeddings: list[np.ndarray] = []
    for i in tqdm(range(0, len(image_paths), config.BATCH_SIZE), desc="Embedding"):
        batch = image_paths[i : i + config.BATCH_SIZE]
        embeddings.append(embed_images(batch))
    matrix = np.vstack(embeddings)

    index = faiss.IndexFlatIP(matrix.shape[1])  # cosine sim (vectors normalized)
    index.add(matrix)
    faiss.write_index(index, str(config.INDEX_PATH))

    metadata = pd.DataFrame(
        {"faiss_id": range(len(image_paths)),
         "path": [str(p) for p in image_paths]}
    )
    metadata.to_parquet(config.METADATA_PATH, index=False)

    print(f"Wrote {config.INDEX_PATH} ({index.ntotal} vectors, dim={matrix.shape[1]})")
    print(f"Wrote {config.METADATA_PATH}")


if __name__ == "__main__":
    main()
