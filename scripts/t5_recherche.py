"""T5 : rechercher les passages les plus proches d'une question."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.retrieve import Retriever


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage : python scripts\\t5_recherche.py "question" [TP]')

    question = sys.argv[1]
    tp = sys.argv[2].upper() if len(sys.argv) > 2 else None
    retriever = Retriever()

    for hit in retriever.search(question, k=4, tp=tp):
        print(f"{hit.score:.2f}  {hit.tp}  {hit.source} \u00a7 {hit.section}")


if __name__ == "__main__":
    main()
