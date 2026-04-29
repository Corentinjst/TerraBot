# TerraBot

> **Status: Work in progress.** TerraBot is under active development. Some
> modules (Terraform generation, end-to-end UI polish, deployment) are still
> being built. Expect breaking changes and incomplete features.

A conversational chatbot that turns a natural-language description of a cloud
infrastructure need into a valid Terraform file, with real-time cost estimates
provided by the Infracost GraphQL API.

## What it does

TerraBot guides the user through a short multi-turn conversation, extracts the
architecture requirements (cloud provider, region, services, budget,
availability constraints), queries Infracost to price the candidate
architecture across AWS, GCP and Azure, proposes the most suitable design,
and — once the user confirms — generates a validated `.tf` file ready to be
applied.

The agent is built as a stateful LangGraph graph: each turn advances through
explicit nodes (`gather_requirements`, `fetch_pricing`, `propose_architecture`,
`await_confirmation`, `generate_terraform`) with conditional routing, and
LLM tokens are streamed live into the Streamlit UI.

## Architecture

```
app/
├── main.py            # Streamlit entrypoint
├── agent/
│   ├── conversation.py  # ConversationManager (facade over the LangGraph graph)
│   ├── graph.py         # StateGraph definition + conditional routing
│   ├── nodes.py         # Async node functions
│   ├── models.py        # GraphState, ArchitectureRequirements, etc.
│   └── prompts.py       # SYSTEM_PROMPT, EXTRACTION_PROMPT, PROPOSAL_PROMPT
├── infracost/
│   ├── client.py        # Async GraphQL client (gql + httpx)
│   ├── mock.py          # Realistic mock for offline dev and demos
│   └── models.py        # Pydantic models for products and pricing
├── terraform/           # Generation + validation (in progress)
└── config.py            # pydantic-settings configuration
```

A diagram of the agent graph is exported to `docs/agent_graph.png` via
`scripts/export_graph.py`.

## Stack

- **LLM:** Claude (Anthropic API) via `langchain-anthropic`
- **Orchestration:** LangGraph (stateful graph with streaming)
- **UI:** Streamlit
- **Pricing API:** Infracost GraphQL
- **HTTP / GraphQL:** `gql` + `httpx`
- **IaC:** Terraform with `terraform validate` for verification
- **Config & validation:** `pydantic-settings`, Pydantic v2
- **Tests:** `pytest` + `pytest-asyncio`
- **Python:** 3.11+

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # fill in ANTHROPIC_API_KEY at minimum
streamlit run app/main.py
```

By default the Infracost client runs in mock mode (`USE_MOCK_INFRACOST=true`)
so the app starts without an Infracost API key. Set the key and flip the flag
in `.env` to query live prices.

## Demo scripts

```bash
python scripts/demo_agent.py            # interactive terminal demo (rich UI)
python scripts/test_infracost_live.py   # exercise the Infracost client end-to-end
python scripts/export_graph.py          # regenerate the agent graph diagram
```

## Tests

```bash
python -m pytest tests/ -v
python -m pytest tests/ -v -m integration   # opt-in: hits the real Infracost API
```

## Roadmap

- [x] Pydantic-typed configuration and module skeleton
- [x] Infracost async client + mock + cache
- [x] Conversational agent with state machine
- [x] LangGraph orchestration with streaming
- [ ] Terraform generation with templated providers and validation loop
- [ ] Cost diff visualization in the Streamlit panel
- [ ] Public demo deployment
