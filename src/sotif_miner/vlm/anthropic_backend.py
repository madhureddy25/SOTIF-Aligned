"""Claude (Anthropic Messages API) as a vision-language backend: no local GPU, much larger than what fits on 6 GB.

Used where the local judges were too weak (journal #14: qwen3-vl 4B/8B recognised 8-12 % of labelled near-misses).
Images go as base64 JPEG blocks; the reply is constrained to the pydantic schema with structured outputs
(`output_config.format`), then validated by the shared retry loop. Thinking is adaptive (always on for this
model); `effort` sets its depth. Credentials come from the environment (`ant auth login` or ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import copy

from .base import VLMError, _RetryingBackend

# JSON-schema keywords that structured outputs does not accept; pydantic still enforces them after parsing.
_DROP = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "default", "title", "minLength",
         "maxLength", "minItems", "maxItems", "pattern"}


def strict_schema(schema: dict) -> dict:
    """Schema for `output_config.format`: unsupported keywords removed, every object closed and fully required."""
    def walk(node):
        if isinstance(node, dict):
            out = {k: walk(v) for k, v in node.items() if k not in _DROP}
            if out.get("type") == "object" and "properties" in out:
                out["additionalProperties"] = False
                out["required"] = list(out["properties"])
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(copy.deepcopy(schema))


class AnthropicBackend(_RetryingBackend):
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 max_side: int = 768, fallbacks: bool = True, client=None):
        super().__init__(max_side)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort, self.max_tokens = client, model, effort, max_tokens
        self.fallbacks = fallbacks
        self.name = f"claude:{model}"

    def _call(self, images_b64, prompt, schema, system):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
                   for b in images_b64]
        content.append({"type": "text", "text": prompt})
        kw = {"model": self.model, "max_tokens": self.max_tokens,
              "messages": [{"role": "user", "content": content}],
              "output_config": {"effort": self.effort,
                                "format": {"type": "json_schema", "schema": strict_schema(schema)}}}
        if system:
            kw["system"] = system
        if self.fallbacks:  # on a policy decline the API re-runs the request on a fallback model
            r = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        else:
            r = self.client.messages.create(**kw)
        if r.stop_reason == "refusal":
            raise VLMError(f"{self.name}: refused ({getattr(r.stop_details, 'category', None)})")
        return "".join(b.text for b in r.content if b.type == "text")
