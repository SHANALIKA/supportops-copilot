import json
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
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def run_assistant(question: str, retriever, debug: bool = False) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    trace: dict[str, Any] = {"question": question, "steps": []}

    routing_prompt = f"""
Classify the user request into one of: billing, bug, account, feature, policy, other.
Return JSON with keys intent, priority, needs_rag, confidence, notes.
User request: {question}
"""
    route = call_groq_json(routing_prompt, model="llama-3.1-8b-instant")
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
You are the ResponseAgent. Draft a helpful support reply.
Use the triage summary and context. Then critique your own draft for missing policy, ambiguity, or risky claims.
Return JSON with keys draft, critique, final.
Question: {question}
Triage summary: {triage}
Context: {context_docs}
"""
    response = _safe_json(call_openrouter_text(reflection_prompt, model="openai/gpt-4o-mini"))
    if "final" not in response:
        response["final"] = response.get("raw", "")
    messages.append(asdict(AgentMessage("ResponseAgent", "User", "final_response", response)))
    trace["steps"].append({"response": response})

    final_answer = response.get("final") or response.get("draft") or "No response generated."
    return {"final_answer": final_answer, "messages": messages, "trace": trace}
