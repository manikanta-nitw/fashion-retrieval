# Fashion Image Retrieval System

Text-to-image search for fashion photos. Given a natural language query like
*"a man wearing a red tie and white shirt in an office"*, the system returns
the most relevant images from an indexed dataset.

Built for the Glance ML Internship assignment. The key contribution is a
**hybrid retrieval pipeline** that fixes vanilla CLIP's compositionality
failure: CLIP scores "red tie + white shirt" and "white tie + red shirt"
almost identically because it does not bind attributes (colors) to the right
objects (garments). This system does.

## Architecture

```
                        OFFLINE (indexing)
  images ──> FashionCLIP image encoder ──> FAISS index (cosine / IP)
                       │
                       └──> zero-shot attribute extraction ──> metadata
                            (251 short prompts: color+garment pairs,
                             environments, styles)

                        ONLINE (query)
  query ──> FashionCLIP text encoder ──> FAISS top-50 candidates
    │                                          │
    └──> rule-based query parser ──> attribute re-ranker
         (color, garment) pairs,       final = 0.5·clip + 0.5·attr
         environment, style                    │
                                          top-k results
```

### Stage 1 — Vector search (baseline)

Every image is embedded with
[FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip)
(a CLIP model fine-tuned on fashion data) and stored in a FAISS
`IndexFlatIP` index. Embeddings are L2-normalized so inner-product search
equals cosine similarity. Queries are embedded with the same model.

### Stage 2 — Zero-shot attribute extraction

At index time, each image is scored against a bank of 251 **short, simple
prompts** ("a photo of a red tie", "a photo taken in a park", ...) using the
same FashionCLIP model. CLIP is reliable on short prompts — compositionality
only breaks in long multi-attribute sentences. Scores above a threshold
become structured attributes per image:

```json
{"garments": [{"type": "tie", "color": "red"}, {"type": "shirt", "color": "white"}],
 "environment": "office", "style": "formal"}
```

This runs directly from the already-computed image embeddings (a single
matrix multiply), so it adds no extra image passes and is fast on CPU.

### Stage 3 — Query parsing + attribute re-ranking

The query is parsed into the same schema by a deterministic rule-based
parser ((color, garment) pairs, environment, style). The FAISS top-50
candidates are re-scored:

```
final_score = 0.5 * clip_similarity + 0.5 * attribute_match
```

`attribute_match` rewards exact (color, garment) pair matches heavily,
partial matches (right garment, wrong color) lightly, plus environment and
style matches. This is what separates "red tie + white shirt" from
"white tie + red shirt".

## Results

Evaluated on the five official assignment queries, baseline vs hybrid
(`python -m notebooks.evaluate`). Side-by-side comparison grids
(baseline top row, hybrid bottom row) are saved to `artifacts/eval/`
and committed in [`results/`](results/):

| # | Category | Query |
|---|----------|-------|
| 1 | Attribute Specific | "A person in a bright yellow raincoat." |
| 2 | Contextual/Place | "Professional business attire inside a modern office." |
| 3 | Complex Semantic | "Someone wearing a blue shirt sitting on a park bench." |
| 4 | Style Inference | "Casual weekend outfit for a city walk." |
| 5 | Compositional | "A red tie and a white shirt in a formal setting." |

Key finding (compositional query): during development, the true
red-tie + white-shirt image was ranked **#5 by baseline CLIP** — it
preferred a red *t-shirt*, the classic attribute-binding failure. The
hybrid re-ranker promoted it to **#1** with a perfect attribute score.
Compositional and multi-attribute queries consistently improve, while
simple single-attribute queries are unchanged — the re-ranker preserves
CLIP's ranking when composition doesn't matter and only intervenes when
it does.

![Baseline vs hybrid — compositional query](results/query_5.png)

## Dataset

~800 images streamed from
[Fashionpedia](https://huggingface.co/datasets/detection-datasets/fashionpedia)
(`python -m indexer.download_dataset --limit 800`), supplemented with
scene-rich photos from Pexels for environment and query coverage
(offices, parks, city streets, yellow raincoats, red tie + white shirt
combinations), since Fashionpedia is garment-focused and contains few
full-scene photos.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Download the dataset (or place your own images in data/images/)
python -m indexer.download_dataset --limit 800

# 2. Build the FAISS index (offline, one-time)
python -m indexer.build_index

# 3. Extract structured attributes (offline, one-time)
python -m indexer.extract_attributes

# 4. Search (hybrid mode is the default)
python -m retriever.search "a man wearing a red tie and white shirt"

# Compare against the CLIP-only baseline
python -m retriever.search "a man wearing a red tie and white shirt" --mode baseline

# Run the full baseline-vs-hybrid evaluation (saves comparison grids)
python -m notebooks.evaluate
```

## Project layout

```
fashion-retrieval/
├── config.py                    # all paths, models, hyperparameters
├── indexer/                     # Part A: offline indexing
│   ├── download_dataset.py      # streams Fashionpedia from HF Hub
│   ├── extract_features.py      # FashionCLIP image/text embeddings
│   ├── build_index.py           # builds FAISS index + metadata
│   └── extract_attributes.py    # zero-shot structured attribute extraction
├── retriever/                   # Part B: online retrieval
│   ├── query_parser.py          # query -> structured attributes
│   ├── rerank.py                # attribute-aware re-ranking
│   └── search.py                # search CLI (baseline / hybrid modes)
├── notebooks/
│   └── evaluate.py              # baseline-vs-hybrid eval, saves image grids
├── data/images/                 # dataset (gitignored)
└── artifacts/                   # index + metadata + eval grids (gitignored)
```

## Design decisions

- **Why not a heavy VLM for attributes?** A captioning/VLM pass (BLIP-2,
  Qwen2-VL) would work but is slow on CPU. Reusing FashionCLIP as a
  zero-shot classifier over short prompts gets the structured attributes
  from a single matrix multiply against embeddings we already have.
- **Why a rule-based query parser?** The attribute vocabulary is closed
  (garments, colors, environments, styles), so a deterministic parser is
  accurate, free, and testable. Swappable for an LLM parser if the
  vocabulary opens up.
- **Why keep the CLIP score in the final ranking?** Attributes are discrete
  and lossy; the CLIP score preserves visual nuance (pose, quality, overall
  scene match) that attributes can't express.

## Future work

- **Locations / weather-aware retrieval** — attach geo-tags and weather
  metadata to images and apply them as pre-search filters or re-ranking
  signals, same pattern as the attribute re-ranker.
- **Higher precision** — a cross-encoder re-ranking stage (e.g. BLIP
  image-text matching head) over the top-10; hard-negative fine-tuning of
  the embedding model; learning the re-rank weights from click feedback.
- **Scale** — the current `IndexFlatIP` is exact search, ideal for ≤100k
  images. At millions of images, swap to `IndexIVFPQ` or HNSW with no
  changes to the rest of the pipeline. Indexing is fully offline and
  shardable; query-time cost is one text embedding + one ANN lookup.