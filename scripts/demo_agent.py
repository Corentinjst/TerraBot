#!/usr/bin/env python3
"""Script de demo interactif pour dialoguer avec l'agent TerraBot.

Affiche le noeud actif du graphe LangGraph, les donnees de pricing
et le chemin parcouru a chaque etape.

Usage :
    python scripts/demo_agent.py

Commandes speciales :
    /reset       — Reinitialise la conversation
    /context     — Affiche le ConversationContext complet en JSON
    /graph       — Affiche l'etat interne du graphe LangGraph
    /scenario N  — Envoie le scenario predefini N (1 a 5)
    /quit        — Quitte le programme
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# Ajouter la racine du projet au path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from app.agent.conversation import ConversationManager
from app.agent.models import ConversationState
from app.config import configure_logging

console = Console()

SCENARIOS: dict[str, str] = {
    "1": "J'ai besoin d'heberger une API REST en Europe avec une base PostgreSQL, budget 300$/mois",
    "2": "Je veux deployer une application ML avec GPU sur AWS, pas de contrainte de budget",
    "3": "Site e-commerce haute disponibilite multi-region AWS + CloudFront, budget 1000$/mois",
    "4": "Stack data : ingestion Kafka, stockage GCS, BigQuery, region US, budget 500$/mois",
    "5": "Petite app Flask + MySQL sur Azure en France, budget 50$/mois max",
}

STATE_COLORS: dict[ConversationState, str] = {
    ConversationState.GATHERING_INFO: "yellow",
    ConversationState.PROPOSING_ARCHITECTURE: "cyan",
    ConversationState.AWAITING_CONFIRMATION: "magenta",
    ConversationState.GENERATING_TERRAFORM: "green",
    ConversationState.DONE: "bold green",
}

# Noeuds du graphe dans l'ordre du flux
_GRAPH_NODES = [
    "gather_requirements",
    "fetch_pricing",
    "propose_architecture",
    "await_confirmation",
    "generate_terraform",
]


def render_state_bar(state: ConversationState) -> None:
    """Affiche un stepper visuel des etats de la machine."""
    parts: list[str] = []
    for s in ConversationState:
        label = s.value.replace("_", " ").title()
        if s == state:
            parts.append(f"[bold {STATE_COLORS[s]}][{label}][/]")
        else:
            parts.append(f"[dim]{label}[/dim]")
    console.print(" → ".join(parts))


def render_graph_path(current_node: str) -> None:
    """Affiche le chemin parcouru dans le graphe LangGraph."""
    parts: list[str] = []
    for node in _GRAPH_NODES:
        if node == current_node:
            parts.append(f"[bold cyan]●{node}[/]")
        elif _GRAPH_NODES.index(node) < _GRAPH_NODES.index(current_node) if current_node in _GRAPH_NODES else False:
            parts.append(f"[green]✓{node}[/]")
        else:
            parts.append(f"[dim]{node}[/dim]")
    console.print("  [bold]Graphe:[/] " + " → ".join(parts))


def render_requirements(response: "AgentResponse") -> None:  # noqa: F821
    """Affiche les requirements extraits sous forme de tableau."""
    reqs = response.requirements
    table = Table(title="Requirements extraits", show_lines=True)
    table.add_column("Champ", style="bold")
    table.add_column("Valeur")

    table.add_row("Providers", ", ".join(p.value for p in reqs.providers) or "—")
    table.add_row("Regions", ", ".join(reqs.regions) or "—")
    table.add_row(
        "Budget (USD/mois)",
        str(reqs.budget_usd_month) if reqs.budget_usd_month is not None else "—",
    )
    table.add_row(
        "Services", ", ".join(reqs.services_needed) or "—"
    )
    table.add_row("Disponibilite", reqs.availability or "—")
    table.add_row(
        "Contraintes", ", ".join(reqs.extra_constraints) or "—"
    )
    table.add_row(
        "Complet ?",
        "[green]Oui[/green]" if reqs.is_complete else "[red]Non[/red]",
    )
    console.print(table)


def render_flags(response: "AgentResponse") -> None:  # noqa: F821
    """Affiche les flags ready_for_*."""
    pricing_color = "green" if response.ready_for_pricing else "red"
    terraform_color = "green" if response.ready_for_terraform else "red"
    console.print(
        f"  ready_for_pricing: [{pricing_color}]{response.ready_for_pricing}[/]  |  "
        f"ready_for_terraform: [{terraform_color}]{response.ready_for_terraform}[/]"
    )
    if response.missing_info:
        console.print(
            f"  [yellow]Info manquante : {', '.join(response.missing_info)}[/yellow]"
        )


def render_pricing_data(manager: ConversationManager) -> None:
    """Affiche les donnees de pricing brutes si disponibles."""
    pricing_data = manager._state.get("pricing_data", [])
    if not pricing_data:
        return

    table = Table(title="Donnees de pricing (Infracost)", show_lines=True)
    table.add_column("Service", style="bold")
    table.add_column("Region")
    table.add_column("Cout/mois", justify="right", style="green")

    total = 0
    for p in pricing_data:
        if hasattr(p, "service_name"):
            table.add_row(
                p.service_name,
                p.region,
                f"${p.monthly_cost:.2f}",
            )
            total += float(p.monthly_cost)

    if total > 0:
        table.add_row("[bold]TOTAL[/bold]", "", f"[bold]${total:.2f}[/bold]")

    console.print(table)


def render_graph_state(manager: ConversationManager) -> None:
    """Affiche l'etat interne complet du graphe."""
    state = manager._state
    info = {
        "current_node": state.get("current_node", "?"),
        "session_id": state.get("session_id", "?"),
        "architecture_confirmed": state.get("architecture_confirmed", False),
        "wants_modification": state.get("wants_modification", False),
        "terraform_ready": state.get("terraform_ready", False),
        "error_message": state.get("error_message"),
        "messages_count": len(state.get("messages", [])),
        "pricing_data_count": len(state.get("pricing_data", [])),
    }
    console.print_json(json.dumps(info, indent=2, default=str))


async def main() -> None:
    """Boucle principale du script de demo."""
    configure_logging("WARNING")

    console.print(
        Panel(
            "[bold green]TerraBot — Demo Agent LangGraph[/bold green]\n"
            "Tape ton message pour dialoguer avec l'agent.\n"
            "Commandes : /reset, /context, /graph, /scenario N, /quit",
            border_style="green",
        )
    )

    manager = ConversationManager()

    while True:
        console.print()
        try:
            user_input = console.input("[bold blue]Toi >[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Au revoir ![/dim]")
            break

        if not user_input:
            continue

        # --- Commandes speciales ---
        if user_input.lower() == "/quit":
            console.print("[dim]Au revoir ![/dim]")
            break

        if user_input.lower() == "/reset":
            manager.reset()
            console.print("[yellow]Conversation reinitialisee.[/yellow]")
            continue

        if user_input.lower() == "/context":
            ctx = manager.get_context()
            console.print_json(ctx.model_dump_json(indent=2))
            continue

        if user_input.lower() == "/graph":
            render_graph_state(manager)
            continue

        if user_input.lower().startswith("/scenario"):
            parts = user_input.split()
            if len(parts) == 2 and parts[1] in SCENARIOS:
                user_input = SCENARIOS[parts[1]]
                console.print(f"[dim]→ Scenario {parts[1]} : {user_input}[/dim]")
            else:
                console.print(
                    "[red]Usage : /scenario N (N entre 1 et 5)[/red]"
                )
                continue

        # --- Envoi du message ---
        with console.status("[bold cyan]L'agent reflechit...[/bold cyan]"):
            response = await manager.send_message(user_input)

        # --- Affichage ---
        console.print()
        console.print(
            Panel(
                Markdown(response.message),
                title="[bold green]TerraBot[/bold green]",
                border_style="green",
            )
        )
        console.print()

        # Noeud actif du graphe
        current_node = manager._state.get("current_node", "?")
        render_graph_path(current_node)

        render_state_bar(response.state)
        render_requirements(response)
        render_flags(response)

        # Donnees de pricing si disponibles
        render_pricing_data(manager)


if __name__ == "__main__":
    asyncio.run(main())
