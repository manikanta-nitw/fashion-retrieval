"""Parse a free-text fashion query into structured attributes.

Rule-based parser that extracts (color, garment) pairs, environment, and
style from queries like "a man wearing a red tie and white shirt in an
office". Kept dependency-free and deterministic so behavior is easy to
reason about and test.
"""

import re
from dataclasses import dataclass, field

# Keep these vocabularies in sync with indexer/extract_attributes.py
GARMENTS = [
    "t-shirt", "raincoat", "shirt", "tie", "dress", "suit", "blazer",
    "jacket", "coat", "jeans", "trousers", "skirt", "shorts", "sweater",
    "hoodie", "hat", "scarf", "boots", "sneakers", "heels", "handbag",
]

COLORS = [
    "red", "white", "black", "blue", "green", "yellow", "orange",
    "pink", "brown", "gray", "grey", "beige", "floral",
]

ENVIRONMENTS = {
    "office": ["office", "workplace", "desk"],
    "park": ["park", "garden", "outdoors", "nature"],
    "street": ["street", "city", "urban", "sidewalk"],
    "beach": ["beach", "seaside", "ocean"],
    "restaurant": ["restaurant", "cafe", "bar"],
    "studio": ["studio"],
}

STYLES = {
    "formal": ["formal", "business", "professional"],
    "casual": ["casual", "relaxed", "everyday"],
    "sporty": ["sporty", "athletic", "sport", "gym"],
    "elegant": ["elegant", "fancy", "chic"],
}


@dataclass
class ParsedQuery:
    garment_colors: list[tuple[str, str]] = field(default_factory=list)  # (color, garment)
    garments_plain: list[str] = field(default_factory=list)  # garment with no color
    environment: str | None = None
    style: str | None = None


def parse_query(query: str) -> ParsedQuery:
    q = query.lower()
    parsed = ParsedQuery()

    # (color, garment) pairs: color word appearing 0-2 words before a garment.
    matched_garments = set()
    for garment in GARMENTS:  # t-shirt before shirt so it wins
        for m in re.finditer(rf"\b{re.escape(garment)}s?\b", q):
            if garment in matched_garments:
                continue
            window = q[max(0, m.start() - 25): m.start()]
            color = next(
                (c for c in COLORS if re.search(rf"\b{c}\b", window)), None
            )
            if color:
                color = "gray" if color == "grey" else color
                parsed.garment_colors.append((color, garment))
            else:
                parsed.garments_plain.append(garment)
            matched_garments.add(garment)
            # "shirt" also matches inside "t-shirt"; suppress the double match
            if garment == "t-shirt":
                matched_garments.add("shirt")

    for env, keywords in ENVIRONMENTS.items():
        if any(re.search(rf"\b{k}\b", q) for k in keywords):
            parsed.environment = env
            break

    for style, keywords in STYLES.items():
        if any(re.search(rf"\b{k}\b", q) for k in keywords):
            parsed.style = style
            break

    return parsed