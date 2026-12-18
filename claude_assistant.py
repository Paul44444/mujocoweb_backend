"""Claude (Anthropic) backend for the public simulation assistant.

The web backend runs on Python 3.8, so it uses anthropic 0.72, the last SDK
release for that Python version. Request fields that release does not know yet
(output_config, fallbacks) are passed through ``extra_body`` unchanged.
"""

from __future__ import annotations

import copy
import os
import re
from typing import Dict, List, Optional

import anthropic


# Models the visitor can pick. The first one is the default.
CLAUDE_MODELS: Dict[str, Dict[str, str]] = {
    "claude-opus-5-5": {"label": "Claude Opus 5.5", "hint": "Most capable, slower"},
    "claude-sonnet-5-5": {"label": "Claude Sonnet 5.5", "hint": "Fast and capable"},
    "claude-haiku-5-5": {"label": "Claude Haiku 5.5", "hint": "Fastest, lightest"},
}
# Server-side refusal fallback ("default" routing) exists for these models only.
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client: Optional[anthropic.Anthropic] = None


class ClaudeUnavailable(RuntimeError):
    """Claude cannot be used right now (no key, key revoked, no credit): another model may answer."""


class ClaudeRefusal(RuntimeError):
    """Claude's safety checks declined the request."""


def claude_configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _get_client() -> anthropic.Anthropic:
    global _client
    if not claude_configured():
        raise ClaudeUnavailable("ANTHROPIC_API_KEY is not set on this backend.")
    if _client is None:
        _client = anthropic.Anthropic(timeout=180.0)
    return _client


def claude_schema(schema: dict) -> dict:
    """Copy a JSON schema without the constraints Claude's structured outputs do not accept.

    Length and item-count limits are dropped here; the caller validates and clamps
    the parsed result afterwards anyway.
    """
    def strip(node):
        if isinstance(node, dict):
            cleaned = {}
            for key, value in node.items():
                if key in ("maxLength", "minLength", "maxItems"):
                    continue
                if key == "minItems" and value not in (0, 1):
                    continue
                cleaned[key] = strip(value)
            return cleaned
        if isinstance(node, list):
            return [strip(item) for item in node]
        return node

    return strip(copy.deepcopy(schema))


def claude_text(
    model: str,
    system: str,
    messages: List[dict],
    *,
    max_tokens: int,
    effort: str,
    json_schema: Optional[dict] = None,
) -> str:
    """Send one Messages request and return the visible text of the answer."""
    if model not in CLAUDE_MODELS:
        raise ValueError(f"Unknown Claude model: {model}")
    client = _get_client()

    # The conversation must start with a user turn.
    while messages and messages[0].get("role") != "user":
        messages = messages[1:]

    output_config: Dict[str, object] = {"effort": effort}
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": claude_schema(json_schema)}
    extra_body: Dict[str, object] = {"output_config": output_config}
    betas: List[str] = []
    if model in SERVER_FALLBACK_MODELS:
        # If a safety check declines, a related model answers instead of nobody.
        betas.append(SERVER_FALLBACK_BETA)
        extra_body["fallbacks"] = "default"

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            betas=betas or anthropic.NOT_GIVEN,
            extra_body=extra_body,
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        raise ClaudeUnavailable(f"Claude rejected the API key ({exc.status_code}).") from exc
    except anthropic.BadRequestError as exc:
        if re.search(r"credit balance|billing", str(exc), re.I):
            raise ClaudeUnavailable("The Anthropic account has no credit left.") from exc
        raise RuntimeError(f"Claude request failed (400): {str(exc)[:400]}") from exc
    except anthropic.RateLimitError as exc:
        raise RuntimeError("Claude is rate-limited right now.") from exc
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f"Claude request failed ({exc.status_code}): {str(exc)[:400]}") from exc
    except anthropic.APIConnectionError as exc:
        raise RuntimeError("The backend could not reach Claude.") from exc

    usage = response.usage
    print(
        f"Claude {response.model}: in={usage.input_tokens} out={usage.output_tokens} "
        f"stop={response.stop_reason}",
        flush=True,
    )
    if response.stop_reason == "refusal":
        raise ClaudeRefusal("Claude declined this request.")
    text = "\n".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()
    if not text:
        raise RuntimeError(f"Claude returned no visible text (stop={response.stop_reason}).")
    if response.stop_reason == "max_tokens" and json_schema is None:
        text += "\n\n[Answer cut off at the length limit.]"
    return text
