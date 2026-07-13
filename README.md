# Fashion Image Retrieval System

Text-to-image search for fashion photos. Given a natural language query like
*"a man wearing a red tie and white shirt in an office"*, the system returns
the most relevant images from an indexed dataset.

## Architecture

Hybrid retrieval in two stages:

1. **Vector search** — every image is embedded with
   [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip)
   (a CLIP model fine-tuned on fashion data) and stored in a FAISS index.
   Queries are embedded with the same model and matched by cosine similarity.
2. **Attribute re-ranking** *(coming in v2)* — a VLM extracts structured
   attributes per image (`garment type + color` pairs, environment, style).
   The top-50 vector candidates are re-scored by attribute match to fix
   compositional queries that vanilla CLIP gets wrong
   (e.g. "red tie + white shirt" vs "white tie + red shirt").

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

1. Put dataset images in `data/images/` (subfolders are fine).
2. Build the index (one-time, offline):

   ```bash
   python -m indexer.build_index
   ```

3. Search:

   ```bash
   python -m retriever.search "woman in a yellow dress walking in a park"
   ```

## Project layout

```
fashion-retrieval/
├── config.py                    # all paths, models, hyperparameters
├── indexer/
│   ├── extract_features.py      # FashionCLIP image/text embeddings
│   ├── extract_attributes.py    # (v2) VLM structured attribute extraction
│   └── build_index.py           # builds FAISS index + metadata
├── retriever/
│   ├── query_parser.py          # (v2) query -> structured attributes
│   ├── search.py                # vector search CLI
│   └── rerank.py                # (v2) attribute-aware re-ranking
├── data/images/                 # dataset (gitignored)
└── artifacts/                   # index + metadata (gitignored)
```

## Scalability notes

- The current `IndexFlatIP` is exact search — ideal for ≤100k images.
  At millions of images, swap to `IndexIVFPQ` or HNSW with no changes
  to the rest of the pipeline.
- Indexing is fully offline and shardable; query-time cost is one text
  embedding + one ANN lookup.
