# SupportOps Copilot

SupportOps Copilot is a Streamlit-based agentic AI app for **real-world support triage**. It helps a support team classify a ticket, retrieve relevant policy or product guidance, and draft a response with a second-pass self-critique.

## What It Does

- Classifies incoming tickets into intent and priority
- Retrieves relevant context from a 20-document support corpus
- Uses two agents with structured JSON handoffs
- Routes work across two AI providers and two model families
- Shows retrieval evaluation for five sample queries

## Agent Design Patterns

- **Router**: `agentic_ai.py` first classifies the request into billing, bug, account, feature, policy, or other.
- **Planning / Task Decomposition**: `agentic_ai.py` breaks the request into routing, triage, context retrieval, drafting, and response review.
- **Reflection / Self-Critique**: the response agent generates a draft and then critiques it before producing the final answer.
- **Tool Use**: `rag.py` performs vector retrieval over the local support corpus and feeds the retrieved context back into the agents.
- **ReAct-style reasoning**: the assistant alternates between reasoning about the ticket and taking a retrieval action before answering.
- **Orchestrator-Worker**: `app.py` orchestrates the flow while `TriageAgent` and `ResponseAgent` act as workers.

## Agents And Communication

Two agents communicate with structured messages:

- `Router` sends a JSON route decision to `TriageAgent`
- `TriageAgent` sends a structured summary to `ResponseAgent`
- `ResponseAgent` returns a structured draft, critique, and final answer to the user

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant R as Router
    participant T as TriageAgent
    participant V as Retrieval/RAG
    participant S as ResponseAgent

    U->>UI: Support question
    UI->>R: structured request
    R->>T: route JSON
    T->>V: retrieve relevant corpus chunks
    V-->>T: top passages
    T->>S: triage summary JSON
    S-->>UI: draft + critique + final JSON
    UI-->>U: supported answer
```

## Models

The app uses two different providers and model families:

| Model | Provider | Purpose | Cost | Latency | Context Window | Reasoning Quality | Why Chosen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama-3.1-8b-instant` | Groq | Fast routing / intent classification | Input `$0.05` / 1M, Output `$0.08` / 1M | Very low, ~560 tps on Groq | 131,072 | Good for structured routing | Cheap, fast, and reliable for simple classification |
| `llama-3.3-70b-versatile` | Groq | Triage synthesis | Input `$0.59` / 1M, Output `$0.79` / 1M | Low, ~280 tps on Groq | 131,072 | Strong reasoning and tool-use | Better quality for triage and policy-sensitive reasoning |
| `openai/gpt-4o-mini` | OpenRouter | Final drafting and critique | Input `$0.15` / 1M, Output `$0.60` / 1M | Low to moderate, provider-dependent | 128K | Strong concise writing | Good balance of cost, speed, and polished response style |

Sources used for these figures:
- [Groq Llama 3.1 8B](https://console.groq.com/docs/model/llama-3.1-8b-instant)
- [Groq Llama 3.3 70B](https://console.groq.com/docs/model/llama-3.3-70b-versatile)
- [OpenRouter GPT-4o mini](https://openrouter.ai/openai/gpt-4o-mini)

## RAG

### Corpus

The knowledge base lives in `data/corpus/` and includes 20 support documents covering billing, exports, password reset, API keys, refunds, SSO, webhooks, alerts, incident response, and related operational policies.

### Chunking Strategy

- Document-level markdown files are split into word chunks
- Chunk size: about 380 words
- Overlap: about 60 words
- Each chunk stores source metadata and chunk index

### Embeddings / ranking

- Default retriever: lightweight local token cosine similarity (no external ML packages required)
- Documents are chunked and ranked by bag-of-words cosine similarity against the query
- Optional path: `chromadb` + `sentence-transformers/all-MiniLM-L6-v2` can be added later if you want dense embeddings

### Vector Store

- Default: in-memory `SimpleRetriever` over `data/corpus/*.md`
- Optional: Chroma persistence under `data/chroma/` (not required to run the app)

### Retrieval Evaluation

Five sample retrieval queries are built into the UI via the `Run retrieval evaluation` toggle.

| Query | Result Summary | Relevance |
| --- | --- | --- |
| Password reset | Should retrieve `password_reset` and `incident_response` | Relevant |
| Export fails after upgrade | Should retrieve `export_limits`, `billing_overview`, `subscription_activation` | Relevant |
| Refund policy | Should retrieve `refund_policy` | Relevant |
| API key rotation | Should retrieve `api_keys` and `incident_response` | Relevant |
| Downgrade mid-cycle | Should retrieve `downgrade_policy` and `billing_overview` | Relevant |

## Setup

1. Create a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Add secrets locally in `.streamlit/secrets.toml` or use environment variables:

```toml
GROQ_API_KEY = "your_groq_key"
OPENROUTER_API_KEY = "your_openrouter_key"
```

4. Launch the app:

```bash
streamlit run app.py
```

## Deployment

This app is ready for Streamlit Community Cloud deployment.

1. Push the repository to GitHub.
2. Open Streamlit Community Cloud.
3. Select the repo and set `app.py` as the main file.
4. Paste your secrets into the Community Cloud Secrets editor.

For secure secret handling, use Streamlit Secrets as documented by Streamlit:
[Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI --> O[Orchestrator]
    O --> G1[Groq Router]
    O --> R[RAG Retriever]
    O --> G2[Groq Triage Agent]
    O --> OR[OpenRouter Response Agent]
    R --> V[(Corpus / SimpleRetriever)]
        G1 --> G2
    G2 --> OR
    OR --> UI
```

## Known Limitations

- Live responses require valid `GROQ_API_KEY` and `OPENROUTER_API_KEY`.
- The corpus is intentionally small and domain-specific to support the assignment.
- Retrieval evaluation is lightweight and qualitative rather than benchmark-grade.
- I could not complete the external GitHub/Streamlit deployment from this sandboxed environment, but the repository is structured for it.

## File Guide

- `app.py`: Streamlit UI and orchestration
- `agentic_ai.py`: agent workflow and structured messages
- `models.py`: model/provider wrappers
- `rag.py`: chunking, embeddings, retrieval, evaluation
- `data/corpus/`: support documents used by RAG

