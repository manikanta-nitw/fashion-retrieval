"""Side-by-side evaluation: baseline CLIP vs hybrid retrieval.

Runs the official assignment queries through both modes and saves a
comparison image grid per query (top row = baseline, bottom row =
hybrid). Also prints a score table. The grids are the key artifacts for
the write-up PDF.

Usage:
    python -m notebooks.evaluate
"""

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

import config
from retriever.search import search

# Official evaluation queries from the assignment PDF.
QUERIES = [
    "A person in a bright yellow raincoat.",           # Attribute Specific
    "Professional business attire inside a modern office.",  # Contextual/Place
    "Someone wearing a blue shirt sitting on a park bench.",  # Complex Semantic
    "Casual weekend outfit for a city walk.",          # Style Inference
    "A red tie and a white shirt in a formal setting.",  # Compositional
]

K = 5
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "eval"


def _plot_row(axes, results: list[dict], label: str) -> None:
    for col, ax in enumerate(axes):
        ax.axis("off")
        if col == 0:
            ax.set_ylabel(label)
        if col >= len(results):
            continue
        r = results[col]
        try:
            img = Image.open(r["path"]).convert("RGB")
        except OSError:
            continue
        ax.imshow(img)
        attr = f"\nattr={r['attr_score']:.2f}" if "attr_score" in r else ""
        ax.set_title(f"#{col + 1} clip={r['clip_score']:.2f}{attr}", fontsize=8)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])


def evaluate() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for qi, query in enumerate(QUERIES, 1):
        print(f"\n=== Query {qi}: {query}")
        baseline = search(query, k=K, mode="baseline")
        hybrid = search(query, k=K, mode="hybrid")

        print(f"{'rank':<5}{'baseline (clip)':<50}{'hybrid (clip+attr)':<50}")
        for i in range(K):
            b = Path(baseline[i]["path"]).name if i < len(baseline) else "-"
            h = Path(hybrid[i]["path"]).name if i < len(hybrid) else "-"
            print(f"{i + 1:<5}{b:<50}{h:<50}")

        fig, axes = plt.subplots(2, K, figsize=(3 * K, 7))
        fig.suptitle(f'"{query}"', fontsize=12)
        _plot_row(axes[0], baseline, "baseline")
        _plot_row(axes[1], hybrid, "hybrid")
        axes[0][0].set_ylabel("baseline (CLIP only)", fontsize=10)
        axes[1][0].set_ylabel("hybrid (CLIP + attrs)", fontsize=10)

        out_path = OUTPUT_DIR / f"query_{qi}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved {out_path}")

    print(f"\nAll comparison grids saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    evaluate()