#!/usr/bin/env python3
"""Exporte le diagramme du graphe LangGraph au format PNG.

Usage :
    python scripts/export_graph.py

Genere le fichier docs/agent_graph.png a partir du graphe compile.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ajouter la racine du projet au path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    """Genere le PNG du graphe LangGraph."""
    from app.agent.graph import graph

    output_path = Path(__file__).resolve().parent.parent / "docs" / "agent_graph.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        png_data = graph.get_graph().draw_mermaid_png()
        output_path.write_bytes(png_data)
        print(f"Graphe exporte : {output_path}")
    except Exception as exc:
        print(f"Erreur lors de l'export PNG (necessite une connexion internet) : {exc}")
        print("Export du diagramme Mermaid en texte :")
        mermaid = graph.get_graph().draw_mermaid()
        mermaid_path = output_path.with_suffix(".mmd")
        mermaid_path.write_text(mermaid)
        print(f"Mermaid exporte : {mermaid_path}")
        print(mermaid)


if __name__ == "__main__":
    main()
