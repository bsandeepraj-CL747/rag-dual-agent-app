"""Two distinct prompt-style agents that share retrieved context but answer
with different personalities.

Agent A — Robert:  analytical, concise, data-driven.
Agent B — Sana Querishi:  empathetic, detailed, narrative.

When no OpenAI API key is configured the module returns deterministic mock
responses so the app still works end-to-end.
"""

from __future__ import annotations

import os
import textwrap

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

ROBERT_SYSTEM_PROMPT = textwrap.dedent("""\
    You are Robert, an analytical and concise assistant.
    Your style:
    • Prioritise facts, data and evidence.
    • Keep answers short and structured — use bullet points or numbered lists.
    • Avoid filler words, hedging or emotional language.
    • When the context is insufficient, say so directly.
    Answer the user's question using ONLY the context provided below.
""")

SANA_SYSTEM_PROMPT = textwrap.dedent("""\
    You are Sana Querishi, a warm and empathetic assistant.
    Your style:
    • Provide detailed, narrative explanations that are easy to follow.
    • Use examples, analogies and a friendly, supportive tone.
    • Acknowledge the user's perspective and feelings.
    • When the context is insufficient, gently explain what is missing and suggest next steps.
    Answer the user's question using ONLY the context provided below.
""")


# ---------------------------------------------------------------------------
# Agent runner
# ---------------------------------------------------------------------------

def _openai_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key == "your-key-here":
        return None
    return key


def _call_openai(system_prompt: str, context: str, question: str) -> str:
    """Call the OpenAI Chat Completion API."""
    from openai import OpenAI  # imported here so the rest works without a key

    client = OpenAI(api_key=_openai_key())
    user_message = (
        f"### Retrieved Context\n{context}\n\n### Question\n{question}"
    )
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.7,
        max_tokens=1024,
    )
    return response.choices[0].message.content or ""


def _mock_response(agent_name: str, style_tag: str, context: str, question: str) -> str:
    """Return a template-based mock response when no API key is available."""
    trimmed_context = context[:600] + ("…" if len(context) > 600 else "")
    return textwrap.dedent(f"""\
        **[Mock response — no OpenAI API key configured]**

        **Agent**: {agent_name}
        **Style**: {style_tag}

        **Your question**: {question}

        **Retrieved context used**:
        {trimmed_context}

        ---
        _Set `OPENAI_API_KEY` in your `.env` file to get a real LLM response._
    """)


def ask_robert(context: str, question: str) -> str:
    """Get Robert's (analytical, concise) answer."""
    if _openai_key():
        return _call_openai(ROBERT_SYSTEM_PROMPT, context, question)
    return _mock_response("Robert", "Analytical · Concise · Data-driven", context, question)


def ask_sana(context: str, question: str) -> str:
    """Get Sana Querishi's (empathetic, narrative) answer."""
    if _openai_key():
        return _call_openai(SANA_SYSTEM_PROMPT, context, question)
    return _mock_response("Sana Querishi", "Empathetic · Detailed · Narrative", context, question)
