import json
import os
import re


def _get_secret(name: str) -> str | None:
    """Resolve API keys from env vars or Streamlit secrets."""
    value = os.environ.get(name) or os.environ.get(name.lower())
    if value:
        return value
    try:
        import streamlit as st

        if hasattr(st, "secrets") and name in st.secrets:
            return st.secrets[name]
        # Nested [api] style is also common
        if hasattr(st, "secrets") and "api" in st.secrets and name in st.secrets["api"]:
            return st.secrets["api"][name]
    except Exception:
        pass
    return None


def _groq_client():
    try:
        from groq import Groq
    except ImportError:
        return None
    api_key = _get_secret("GROQ_API_KEY")
    return Groq(api_key=api_key) if api_key else None


def _openrouter_client():
    try:
        from openai import OpenAI
    except ImportError:
        return None
    api_key = _get_secret("OPENROUTER_API_KEY")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1") if api_key else None


def _offline_route(prompt: str) -> dict:
    prompt_lower = prompt.lower()
    billing_tokens = ["invoice", "refund", "billing", "export", "downgrade", "upgrade", "subscription", "payment"]
    security_tokens = ["password", "api key", "sso", "credential", "security", "incident"]
    account_tokens = ["member", "workspace", "invite", "login"]
    if any(token in prompt_lower for token in billing_tokens):
        intent = "billing"
    elif any(token in prompt_lower for token in security_tokens):
        intent = "account"
    elif any(token in prompt_lower for token in account_tokens):
        intent = "account"
    else:
        intent = "other"
    priority = "high" if any(t in prompt_lower for t in ["security", "incident", "refund", "blocked"]) else "medium"
    return {
        "intent": intent,
        "priority": priority,
        "needs_rag": True,
        "confidence": 0.55,
        "notes": "Offline fallback mode because GROQ_API_KEY or groq package is missing.",
    }


def _offline_triage(prompt: str) -> dict:
    context_bits = re.findall(r"'text':\s*'([^']+)'", prompt)
    if not context_bits:
        context_bits = re.findall(r'"text":\s*"([^"]+)"', prompt)
    summary_source = context_bits[0] if context_bits else "No corpus context was available."
    return {
        "summary": f"Offline triage based on local policy context: {summary_source[:280]}",
        "recommended_action": (
            "Confirm plan status and related settings, apply the matching policy guidance from the corpus, "
            "and escalate if security or billing integrity is at risk."
        ),
        "questions_for_customer": [
            "What plan is the account currently on?",
            "When did the issue start, and can you share any error message or screenshot?",
        ],
        "confidence": 0.5,
        "notes": "Offline triage fallback (no live Groq model).",
    }


def call_groq_json(prompt: str, model: str) -> dict:
    client = _groq_client()
    if client is None:
        if "TriageAgent" in prompt or "recommended_action" in prompt:
            return _offline_triage(prompt)
        return _offline_route(prompt)
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    content = completion.choices[0].message.content or "{}"
    return json.loads(content)


def _offline_response(prompt: str) -> str:
    context_bits = re.findall(r"'text':\s*'([^']+)'", prompt)
    if not context_bits:
        context_bits = re.findall(r'"text":\s*"([^"]+)"', prompt)
    policy = " ".join(context_bits[:3]).strip()
    if policy:
        final = (
            "Based on the internal support corpus (offline mode):\n\n"
            f"{policy}\n\n"
            "Next steps for support: confirm the customer's plan and recent changes, "
            "apply the guidance above, and escalate if the issue affects security, billing integrity, "
            "or multiple customers. Add GROQ_API_KEY and OPENROUTER_API_KEY for live multi-agent drafting."
        )
    else:
        final = (
            "The app is running in offline fallback mode with no retrieved policy text. "
            "Add OPENROUTER_API_KEY (and GROQ_API_KEY) to generate a full live response."
        )
    return json.dumps(
        {
            "draft": final,
            "critique": "Offline mode cannot run live self-critique; response is grounded only in local corpus snippets.",
            "final": final,
        }
    )


def call_openrouter_text(prompt: str, model: str) -> str:
    client = _openrouter_client()
    if client is None:
        return _offline_response(prompt)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful support operations assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content
