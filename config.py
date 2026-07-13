"""Central configuration for the fashion retrieval system.

All paths, model names, and hyperparameters live here so nothing is
hardcoded inside the pipeline modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"          # put your dataset images here
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

INDEX_PATH = ARTIFACTS_DIR / "index.faiss"
METADATA_PATH = ARTIFACTS_DIR / "metadata.parquet"
ATTRIBUTES_PATH = ARTIFACTS_DIR / "attributes.json"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Fashion-tuned CLIP — noticeably better than vanilla CLIP on garments.
CLIP_MODEL_NAME = "patrickjohncyh/fashion-clip"

# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 5                 # final results returned to the user
CANDIDATE_POOL = 50       # candidates fetched from FAISS before re-ranking

# Re-ranking weights: final = ALPHA * cosine_sim + BETA * attribute_match
ALPHA = 0.6
BETA = 0.4
