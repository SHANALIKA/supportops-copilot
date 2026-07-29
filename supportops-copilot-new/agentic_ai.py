import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from rag import retrieve_context
from models import call_groq_json, call_openrouter_text


@dataclass
class AgentMessage:
    sender: str
    recipient: str
    kind: str
    payload: dict[str, Any]


def _safe_json(text: str) -> dict[str, Any]:
    if not text:
        return {"raw": ""}
    cleaned = text.strip()
    # Strip markdown code fences if the model wrapped JSON
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"raw": str(parsed)}
    except json.JSONDecodeError:
        return {"raw": text}


def _as_plain_text(value: Any) -> str:
    """Ensure the user-facing answer is plain text, not a JSON blob."""
    if value is None:
        return ""
    if isinstance(value, dict):
        # Prefer nested final/draft if model nested the structure
        nested = value.get("final") or value.get("draft")
        if nested:
            return _as_plain_text(nested)
        return json.dumps(value, indent=2)
    text = str(value).strip()
    # If the "final" field itself is a JSON string of the full payload, unwrap it
    if text.startswith("{") and ("\"final\"" in text or "'final'" in text):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                inner = parsed.get("final") or parsed.get("draft")
                if inner and inner != text:
                    return _as_plain_text(inner)
        except json.JSONDecodeError:
            pass
    return text


def run_assistant(question: str, retriever, debug: bool = False) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    trace: dict[str, Any] = {"question": question, "steps": []}

    routing_prompt = f"""
Classify the user request into one of: billing, bug, account, feature, policy, other.
Return JSON with keys intent, priority, needs_rag, confidence, notes.
needs_rag must be a boolean true or false.
User request: {question}
"""
    route = call_groq_json(routing_prompt, model="llama-3.1-8b-instant")
    # Normalize needs_rag to boolean
    needs_rag = route.get("needs_rag", True)
    if isinstance(needs_rag, str):
        needs_rag = needs_rag.strip().lower() in {"true", "1", "yes", "rag", "y"}
    route["needs_rag"] = bool(needs_rag)
    messages.append(asdict(AgentMessage("Router", "TriageAgent", "route", route)))
    trace["steps"].append({"router": route})

    context_docs = []
    if route.get("needs_rag", True):
        context_docs = retrieve_context(retriever, question, k=4)

    triage_prompt = f"""
You are the TriageAgent. Produce a short structured incident summary.
Use this JSON schema:
{{"summary": "...", "recommended_action": "...", "questions_for_customer": ["..."], "confidence": 0-1}}
Question: {question}
Relevant context:
{context_docs}
"""
    triage = call_groq_json(triage_prompt, model="llama-3.3-70b-versatile")
    messages.append(asdict(AgentMessage("TriageAgent", "ResponseAgent", "triage_summary", triage)))
    trace["steps"].append({"triage": triage, "context": context_docs})

    reflection_prompt = f"""
You are the ResponseAgent. Draft a helpful support reply for a human support agent to send.
Use the triage summary and context. Then critique your own draft for missing policy, ambiguity, or risky claims.

Return ONLY valid JSON with these keys:
- draft: string (first draft of the reply)
- critique: string (short self-critique)
- final: string (polished reply in plain prose only — no JSON, no code fences, no markdown headings)

Question: {question}
Triage summary: {triage}
Context: {context_docs}
"""
    response = _safe_json(call_openrouter_text(reflection_prompt, model="openai/gpt-4o-mini"))
    if "final" not in response:
        response["final"] = response.get("draft") or response.get("raw", "")
    messages.append(asdict(AgentMessage("ResponseAgent", "User", "final_response", response)))
    trace["steps"].append({"response": response})

    final_answer = _as_plain_text(
        response.get("final") or response.get("draft") or response.get("raw") or "No response generated."
    )
    return {"final_answer": final_answer, "messages": messages, "trace": trace}
