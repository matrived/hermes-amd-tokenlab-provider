"""AMD Token Lab model provider for Hermes Agent.

AMD Token Lab is AMD's inference service for AMD AI Developer Program members: open models on
AMD Instinct GPUs behind an OpenAI-compatible Chat Completions API at
``https://api.tokenlab.amd.com/v1`` (``/models``, ``/chat/completions``, streaming, tool calls; no
Responses API). Keys and docs: https://notebooks.amd.com/tokenlab. Model metadata (context and
output limits, modalities) comes from models.dev, where the provider id is ``amd-tokenlab``.

This plugin registers one provider profile and nothing else. Requests go through Hermes's own
OpenAI-compatible client; the plugin makes no network calls of its own.

Request quirk: ``reasoning_effort`` is a top-level field and the accepted levels differ per model.
The DeepSeek V4 models and Qwen4 take the full OpenAI-compatible set; Qwen3.8 takes none/low/medium/xhigh and
answers HTTP 400 to ``minimal``, ``high`` and ``max``. Requests are clamped onto the model's levels
(nearest weaker level, never stronger). Models whose levels have not been verified get no effort
field. An unset effort sends nothing (the server default applies); thinking off sends ``none``.
"""

from __future__ import annotations

from typing import Any

from agent.reasoning_effort import clamp_effort
from providers import register_provider
from providers.base import ProviderProfile

PROVIDER_ID = "amd-tokenlab"
BASE_URL = "https://api.tokenlab.amd.com/v1"
SIGNUP_URL = "https://notebooks.amd.com/tokenlab"

# Not "tokenlab": models.dev has an unrelated provider with that id.
_ALIASES = ("amd-token-lab",)

# Wire levels the server accepts, keyed by lowercase model-id prefix (checked against the live API).
_EFFORTS_BY_PREFIX: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepseek-v4", ("none", "minimal", "low", "medium", "high", "xhigh", "max")),
    ("qwen3.8", ("none", "low", "medium", "xhigh")),
    ("qwen4", ("none", "minimal", "low", "medium", "high", "xhigh", "max")),
)

# Routing endpoints listed by /v1/models that are not chat models.
_NON_CHAT_MODELS = frozenset({"clef", "d3", "d3-flash"})

# Curated, tool-calling models for the picker when the live list is unavailable; the first is the default.
# MiniCPM-V-4.7-1B is served too (it shows up in the live list) but its tool calling is not reliable
# enough for agent use.
_CURATED_MODELS = (
    "DeepSeek-V4.1-Flash",
    "DeepSeek-V4-Flash",
    "Qwen3.8-27B",
    "Qwen4-35B-A3B",
    "Gemma-4-31B-IT",
    "MiniCPM-V-4.7-35B-A3B",
    "MiniCPM5-2B",
)


def _bare_model(model: str | None) -> str:
    return (model or "").strip().rsplit("/", 1)[-1].lower()


def reasoning_levels(model: str | None) -> tuple[str, ...] | None:
    """Wire levels Token Lab accepts for *model* (``none`` included), or None when not verified."""
    name = _bare_model(model)
    return next((levels for prefix, levels in _EFFORTS_BY_PREFIX if name.startswith(prefix)), None)


def setup_levels(model: str) -> tuple[str, ...]:
    """Levels the ``hermes model`` effort step offers for *model*; ``()`` skips the step."""
    return tuple(level for level in reasoning_levels(model) or () if level != "none")


class AMDTokenLabProfile(ProviderProfile):
    """AMD Token Lab: top-level ``reasoning_effort`` with per-model level sets."""

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return reasoning_levels(model)

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        supported = reasoning_levels(model)
        if not supported or not isinstance(reasoning_config, dict):
            return {}, {}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        if reasoning_config.get("enabled") is False or effort in {"none", "off", "disabled"}:
            return {}, {"reasoning_effort": "none"}
        if not effort:
            return {}, {}
        # Nearest weaker supported level, never stronger (Qwen3.8: high -> medium, max -> xhigh).
        return {}, {"reasoning_effort": clamp_effort(effort, supported)}

    def normalize_model_id(self, model: str, *, api_key: str = "") -> str | None:
        """Drop a copied ``amd-tokenlab/`` (or alias) prefix; Token Lab model ids are bare."""
        prefix, sep, rest = (model or "").partition("/")
        if sep and rest.strip() and prefix.strip().lower() in (self.name, *self.aliases):
            return rest.strip()
        return None

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0,
    ) -> list[str] | None:
        ids = super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        return None if ids is None else [m for m in ids if m.lower() not in _NON_CHAT_MODELS]


amd_tokenlab = AMDTokenLabProfile(
    name=PROVIDER_ID,
    aliases=_ALIASES,
    display_name="AMD Token Lab",
    description="AMD Token Lab: OpenAI-compatible inference on AMD Instinct GPUs",
    signup_url=SIGNUP_URL,
    env_vars=("AMD_TOKENLAB_API_KEY", "AMD_TOKENLAB_BASE_URL"),
    base_url=BASE_URL,
    auth_type="api_key",
    default_aux_model="Gemma-4-31B-IT",
    fallback_models=_CURATED_MODELS,
    setup_reasoning_efforts=setup_levels,
    models_dev_id=PROVIDER_ID,
    catalog_aliases=True,
    overlay_aliases=_ALIASES,
    # models.dev lists the provider without a base-URL override variable; supply it here.
    provider_overlay={
        "extra_env_vars": ("AMD_TOKENLAB_API_KEY",),
        "base_url_override": BASE_URL,
        "base_url_env_var": "AMD_TOKENLAB_BASE_URL",
    },
)

register_provider(amd_tokenlab)
