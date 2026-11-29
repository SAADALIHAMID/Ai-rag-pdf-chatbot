from typing import List, Dict, Any, AsyncGenerator, Optional
import os
import json
import logging
import asyncio
import time
from groq import Groq
from app.config import settings

logger = logging.getLogger(__name__)


def _is_rate_limit_error(error: Exception) -> bool:
    """True for Groq 429 rate-limit errors (SDK or message text)."""
    if getattr(error, "status_code", None) == 429:
        return True
    text = str(error).lower()
    return "429" in text or "rate_limit" in text or "rate limit" in text


def _retry_after_seconds(error: Exception) -> float:
    """Seconds Groq asks us to wait ("try again in 6.7s"), clamped 2-20s."""
    import re as _re

    match = _re.search(r"try again in ([0-9.]+)s", str(error))
    if match:
        try:
            return max(2.0, min(20.0, float(match.group(1))))
        except ValueError:
            pass
    return 8.0


def _call_with_rate_limit_retry(call):
    """Run a Groq call, retrying up to 2 extra times on 429 rate limits.

    The free tier is 8,000 tokens/minute, and a research job's tool loop
    can brush against it. Groq's own message says how long to wait.
    """
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            return call()
        except Exception as e:
            last_error = e
            if _is_rate_limit_error(e) and attempt < 2:
                delay = _retry_after_seconds(e)
                logger.warning(
                    "Groq rate limit (429); retrying in %ss (attempt %s/3)",
                    delay,
                    attempt + 1,
                )
                time.sleep(delay)
                continue
            raise
    raise last_error  # pragma: no cover - loop always returns or raises


class GroqLLMClient:
    def __init__(self):
        self._client = None

    def get_client(self) -> Optional[Groq]:
        api_key = settings.GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
        if not api_key or api_key.strip() in ["your_groq_api_key_here", ""]:
            return None
        if self._client is None:
            self._client = Groq(api_key=api_key.strip())
        return self._client

    def format_prompt(self, query: str, top_chunks: List[Dict[str, Any]]) -> str:
        """
        Formats the strict guardrail prompt with verified Top 3 reranked context chunks.
        """
        formatted_chunks = []
        for i, chunk in enumerate(top_chunks):
            chunk_header = f"[Chunk {i+1} | Source: {chunk.get('filename')} | Page: {chunk.get('page_number', 'N/A')} | Score: {chunk.get('rerank_score', chunk.get('score', 0.0)):.3f}]"
            formatted_chunks.append(f"{chunk_header}\n{chunk.get('text', '')}")

        context_body = "\n---\n".join(formatted_chunks) if formatted_chunks else "NO CONTEXT AVAILABLE."

        prompt = settings.STRICT_PROMPT_TEMPLATE.format(
            context=context_body,
            query=query
        )
        return prompt

    def complete(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> str:
        """
        Single non-streaming completion via the configured Groq model.
        Used by the summarizer (and later agents) — raises RuntimeError
        when no API key is configured, so callers can map it to a 503.

        Reasoning-model note: gpt-oss-120b spends a large share of the
        token budget on reasoning tokens (measured ~500 on a summary call).
        If a call returns empty content with finish_reason "length", the
        budget ran out before any content token was emitted — retry once
        with double the budget instead of returning an empty string.
        """
        client = self.get_client()
        if client is None:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Add it to the .env file."
            )
        budget = max_tokens
        for _attempt in range(2):
            chat_completion = _call_with_rate_limit_retry(
                lambda: client.chat.completions.create(
                    messages=messages,
                    model=settings.GROQ_MODEL,
                    temperature=temperature,
                    max_tokens=budget,
                    stream=False,
                )
            )
            choice = chat_completion.choices[0]
            content = (choice.message.content or "").strip()
            if content:
                return content
            if choice.finish_reason == "length" and budget < 4096:
                logger.warning(
                    "Groq returned empty content (finish=length, budget=%s); "
                    "retrying with %s",
                    budget,
                    budget * 2,
                )
                budget *= 2
                continue
            raise RuntimeError("Groq returned an empty response.")
        raise RuntimeError("Groq returned an empty response.")

    def complete_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """One Groq chat call with OpenAI-compatible tool calling.

        Returns {"content": str, "tool_calls": [{id, name, arguments}]}.
        ``arguments`` is already parsed to a dict ({} on parse failure).
        Raises RuntimeError when no API key is configured or the model
        returns neither content nor tool calls. Mirrors complete()'s
        retry: an empty content-only reply with finish_reason "length"
        is retried once with double the budget.
        """
        client = self.get_client()
        if client is None:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Add it to the .env file."
            )
        budget = max_tokens
        for _attempt in range(2):
            chat_completion = _call_with_rate_limit_retry(
                lambda: client.chat.completions.create(
                    messages=messages,
                    model=settings.GROQ_MODEL,
                    temperature=temperature,
                    max_tokens=budget,
                    tools=tools,
                    tool_choice="auto",
                    stream=False,
                )
            )
            choice = chat_completion.choices[0]
            message = choice.message
            content = (message.content or "").strip()
            tool_calls = []
            for call in getattr(message, "tool_calls", None) or []:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except (json.JSONDecodeError, TypeError):
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                tool_calls.append(
                    {
                        "id": call.id,
                        "name": call.function.name,
                        "arguments": arguments,
                    }
                )
            if content or tool_calls:
                return {"content": content, "tool_calls": tool_calls}
            if choice.finish_reason == "length" and budget < 8192:
                logger.warning(
                    "Groq tool call returned empty (finish=length, budget=%s); "
                    "retrying with %s",
                    budget,
                    budget * 2,
                )
                budget *= 2
                continue
            raise RuntimeError("Groq returned an empty response.")
        raise RuntimeError("Groq returned an empty response.")

    async def stream_answer(
        self,
        query: str,
        top_chunks: List[Dict[str, Any]]
    ) -> AsyncGenerator[str, None]:
        """
        Streams response tokens in real-time from the configured Groq model.
        Strictly obeys the absence rule and guardrail prompt, with conversational greeting handling.
        """
        # Conversational Greeting Handler: If user sends a greeting, reply politely instead of absence refusal
        clean_q = query.strip().lower()
        greetings = {"hi", "hy", "hello", "hey", "salam", "assalam o alaikum", "aoa", "greetings", "good morning", "good evening", "who are you", "help", "what can you do"}
        # Whole-word match only: the FIRST word must be a greeting word, or the
        # whole query must be a greeting phrase. Prefix matching broke real
        # queries such as "history" / "hybrid" ("hi"/"hy" prefix).
        greeting_words = {"hi", "hy", "hello", "hey", "salam", "aoa", "greetings"}
        first_word = clean_q.split(" ", 1)[0].strip(".,!?") if clean_q else ""
        if clean_q in greetings or first_word in greeting_words:
            doc_name = top_chunks[0].get("filename") if top_chunks else "your document"
            greeting_msg = (
                f"Hello! 👋 I am your Document AI Assistant, operating under strict mathematical fact-grounding.\n\n"
                f"I am actively connected to **{doc_name}**. Ask me any question (e.g. summaries, key requirements, or specific prompt guidelines) and I will provide answers directly from the text with verified citations!"
            )
            for word in greeting_msg.split(" "):
                yield word + " "
                await asyncio.sleep(0.015)
            return

        # If no chunks were found at all — reply in English (same wording
        # as the ABSENCE RULE in STRICT_PROMPT_TEMPLATE).
        if not top_chunks:
            yield "I couldn't find the answer in the uploaded document."
            return

        client = self.get_client()
        if client is None:
            # Helpful fallback stream for testing before putting key
            notice = (
                "[Notice: GROQ_API_KEY is not configured yet in .env]\n\n"
                "Top verified context retrieved from document:\n\n"
            )
            for token in notice.split(" "):
                yield token + " "
                await asyncio.sleep(0.02)

            for i, chunk in enumerate(top_chunks):
                excerpt = f"• **Page {chunk.get('page_number', '1')}**: \"{chunk.get('text', '')[:200]}...\"\n"
                for word in excerpt.split(" "):
                    yield word + " "
                    await asyncio.sleep(0.01)

            reminder = "\n\n👉 *Please add your free `GROQ_API_KEY` into the `.env` file to enable live Groq streaming responses!*"
            yield reminder
            return

        prompt = self.format_prompt(query, top_chunks)

        # Send the guardrail instruction as a separate system-role message
        # instead of bundling instruction + context into one user message.
        # STRICT_PROMPT_TEMPLATE starts with the system instruction and laws;
        # everything from "[CONTEXT START]" on is the user-visible context.
        if "[CONTEXT START]" in prompt:
            system_prompt, _, user_prompt = prompt.partition("[CONTEXT START]")
            messages = [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": "[CONTEXT START]" + user_prompt},
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        try:
            chat_completion = client.chat.completions.create(
                messages=messages,
                model=settings.GROQ_MODEL,
                temperature=0.1,  # Low temperature for strict factual grounding & zero hallucination
                max_tokens=2048,
                stream=True,
            )

            for chunk in chat_completion:
                content = chunk.choices[0].delta.content
                if content:
                    yield content

        except Exception as e:
            logger.error(f"Error invoking Groq API: {e}", exc_info=True)
            yield f"\n[Groq API Error: {str(e)}]"

# Global singleton
llm_client = GroqLLMClient()
