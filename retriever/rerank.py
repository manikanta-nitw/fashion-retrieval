"""Attribute-based re-ranking of CLIP retrieval candidates.

Combines the CLIP cosine similarity with a structured attribute-match
score. This fixes CLIP's compositionality failure: "red tie and white
shirt" vs "white tie and red shirt" produce near-identical CLIP scores,
but very different attribute-match scores.

final_score = ALPHA * clip_similarity + BETA * attribute_match
"""

import json

from retriever.query_parser import ParsedQuery

ALPHA = 0.5  # weight for CLIP cosine similarity
BETA = 0.5   # weight for attribute match

# Component weights within the attribute-match score.
W_PAIR = 1.0        # exact (color, garment) pair match
W_GARMENT = 0.35    # garment present but wrong/unknown color
W_ENV = 0.6         # environment match
W_STYLE = 0.3       # style match


def attribute_match(parsed: ParsedQuery, attributes_json: str | None) -> float:
    """Score in [0, 1]: how well image attributes satisfy the parsed query."""
    if not attributes_json:
        return 0.0
    attrs = json.loads(attributes_json)

    image_pairs = {
        (g["color"], g["type"]): g.get("score", 1.0)
        for g in attrs.get("garments", [])
    }
    image_garments = {g["type"] for g in attrs.get("garments", [])}

    achieved = 0.0
    possible = 0.0

    for color, garment in parsed.garment_colors:
        possible += W_PAIR
        if (color, garment) in image_pairs:
            # Scale credit by detection confidence: a marginal detection
            # (~0.20) earns partial credit, a confident one (0.28+) earns
            # full credit. Suppresses zero-shot false positives.
            conf = min(1.0, max(0.0, (image_pairs[(color, garment)] - 0.18) / 0.10))
            achieved += W_PAIR * conf
        elif garment in image_garments:
            achieved += W_GARMENT

    for garment in parsed.garments_plain:
        possible += W_GARMENT
        if garment in image_garments:
            achieved += W_GARMENT

    if parsed.environment:
        possible += W_ENV
        if attrs.get("environment") == parsed.environment:
            achieved += W_ENV

    if parsed.style:
        possible += W_STYLE
        if attrs.get("style") == parsed.style:
            achieved += W_STYLE

    if possible == 0.0:
        return 0.0
    return achieved / possible


def rerank(
    parsed: ParsedQuery,
    candidates: list[dict],
) -> list[dict]:
    """Re-rank candidates (each with clip_score + attributes) in place.

    Each candidate dict must have keys: "clip_score", "attributes".
    Adds "attr_score" and "final_score" keys.
    """
    for c in candidates:
        c["attr_score"] = attribute_match(parsed, c.get("attributes"))
        c["final_score"] = ALPHA * c["clip_score"] + BETA * c["attr_score"]
    return sorted(candidates, key=lambda c: -c["final_score"])