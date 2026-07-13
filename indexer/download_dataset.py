"""Download a working dataset for the retrieval system.

Streams images from the Fashionpedia dataset on the Hugging Face Hub and
saves them locally. Fashionpedia is garment-focused; for environment
coverage (office / park / street) supplement with scene photos placed in
the same images directory.

Usage:
    python -m indexer.download_dataset --limit 800
"""

import argparse
import io

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

import config

DATASET_ID = "detection-datasets/fashionpedia"


def download(limit: int) -> None:
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Streaming up to {limit} images from {DATASET_ID} ...")
    ds = load_dataset(DATASET_ID, split="val", streaming=True)

    saved = 0
    for i, sample in enumerate(tqdm(ds, total=limit, desc="Downloading")):
        if saved >= limit:
            break
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.open(io.BytesIO(image["bytes"]))
        image = image.convert("RGB")

        # Skip tiny images (icons, crops) - not useful for retrieval.
        if image.width < 200 or image.height < 200:
            continue

        out_path = config.IMAGES_DIR / f"fashionpedia_{i:05d}.jpg"
        image.save(out_path, "JPEG", quality=90)
        saved += 1

    print(f"Saved {saved} images to {config.IMAGES_DIR}")
    print("Next: python -m indexer.build_index")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=800, help="Max images to download"
    )
    args = parser.parse_args()
    download(args.limit)


if __name__ == "__main__":
    main()