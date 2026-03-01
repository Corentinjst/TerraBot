# 🌱 TerraBot

> Chatbot conversationnel qui transforme un besoin d'infrastructure exprimé en
> langage naturel en un fichier Terraform valide, avec estimation de coût
> temps-réel via l'API Infracost.

TerraBot interroge Infracost (AWS, GCP, Azure) pour chiffrer l'architecture
proposée, puis génère et valide programmatiquement un fichier `.tf` prêt à
l'emploi — le tout en quelques tours de conversation.

## Démarrage rapide

```bash
pip install -r requirements.txt
cp .env.example .env           # puis remplir ANTHROPIC_API_KEY au minimum
streamlit run app/main.py
```

## Stack

Python 3.11+ · Claude API · Streamlit · Pydantic · `gql`/`httpx` · Jinja2 · `terraform validate`

## Tests

```bash
python -m pytest tests/ -v
```