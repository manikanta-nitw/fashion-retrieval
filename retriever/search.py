"""Text-to-image search over the FAISS index.

Two modes:
  baseline - pure CLIP vector search (v1)
  hybrid   - CLIP retrieval of top-50 candidates, then attribute-based
             re-ranking (v2, fixes compositional queries)

Usage:
    python -m retriever.search "a man wearing a red tie and white shirt"
    python -m retriever.search "a man wearing a red tie and white shirt" --mode baseline
"""

import argparse

import faiss
import pandas as pd

import config
from indexer.extract_features import embed_text
from retriever.query_parser import parse_query
from retriever.rerank import rerank

CANDIDATE_POOL = 50  # candidates fetched from FAISS before re-ranking


def load_index() -> tuple[faiss.Index, pd.DataFrame]:
    if not config.INDEX_PATH.exists():
        raise FileNotFoundError(
            "Index not found. Run `python -m indexer.build_index` first."
        )
    index = faiss.read_index(str(config.INDEX_PATH))
    metadata = pd.read_parquet(config.METADATA_PATH)
    return index, metadata


def _candidates(query: str, pool: int) -> list[dict]:
    index, metadata = load_index()
    query_vec = embed_text(query)
    scores, ids = index.search(query_vec, min(pool, index.ntotal))
    has_attrs = "attributes" in metadata.columns
    return [
        {
            "path": metadata.iloc[int(i)]["path"],
            "clip_score": float(s),
            "attributes": metadata.iloc[int(i)]["attributes"] if has_attrs else None,
        }
        for s, i in zip(scores[0], ids[0])
        if i != -1
    ]


def search(query: str, k: int = config.TOP_K, mode: str = "hybrid") -> list[dict]:
    """Return the top-k images for a natural language query."""
    if mode == "baseline":
        results = _candidates(query, pool=k)
        for r in results:
            r["final_score"] = r["clip_score"]
        return results

    candidates = _candidates(query, pool=CANDIDATE_POOL)
    if candidates and candidates[0]["attributes"] is None:
        print(
            "[warn] No attributes found in metadata - run "
            "`python -m indexer.extract_attributes` for hybrid mode. "
            "Falling back to CLIP-only ranking."
        )
        for c in candidates:
            c["final_score"] = c["clip_score"]
        return candidates[:k]

    parsed = parse_query(query)
    return rerank(parsed, candidates)[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search fashion images by text.")
    parser.add_argument("query", type=str, help="Natural language query")
    parser.add_argument("-k", type=int, default=config.TOP_K, help="Results to return")
    parser.add_argument(
        "--mode",
        choices=["baseline", "hybrid"],
        default="hybrid",
        help="baseline = CLIP only, hybrid = CLIP + attribute re-ranking",
    )
    args = parser.parse_args()

    results = search(args.query, k=args.k, mode=args.mode)
    print(f'\nTop {len(results)} results for: "{args.query}"  (mode={args.mode})\n')
    for rank, r in enumerate(results, 1):
        attr = f" attr={r['attr_score']:.2f}" if "attr_score" in r else ""
        print(
            f"{rank}. [final={r['final_score']:.4f} clip={r['clip_score']:.4f}{attr}] {r['path']}"
        )


if __name__ == "__main__":
    main()