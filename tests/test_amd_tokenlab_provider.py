"""Tests for the AMD Token Lab model-provider plugin, loaded from an installed copy."""

from __future__ import annotations

import pytest

from conftest import INSTALL_NAME, PLUGIN_ROOT

_CREDS = {
    "provider": "amd-tokenlab",
    "api_key": "tokenlab-live-key",
    "base_url": "https://api.tokenlab.amd.com/v1",
    "source": "AMD_TOKENLAB_API_KEY",
}

_ALL_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")


@pytest.fixture
def profile():
    from providers import get_provider_profile

    prof = get_provider_profile("amd-tokenlab")
    assert prof is not None, "plugin was not discovered from HERMES_HOME/plugins"
    return prof


def _wire(profile, model, reasoning_config):
    return profile.build_api_kwargs_extras(reasoning_config=reasoning_config, model=model)


# ── Manifest and discovery ───────────────────────────────────────────────────


def test_manifest_and_no_python_dependencies():
    import hermes_yaml
    from pm.workspace import read_python_declaration

    manifest = hermes_yaml.safe_load((PLUGIN_ROOT / "plugin.yaml").read_text(encoding="utf-8"))
    assert manifest["name"] == INSTALL_NAME
    assert manifest["kind"] == "model-provider"
    assert manifest["requires_hermes"].startswith(">=")
    assert [entry["name"] for entry in manifest["requires_env"]] == ["AMD_TOKENLAB_API_KEY"]
    assert read_python_declaration(PLUGIN_ROOT).installs_packages is False


def test_discovered_from_installed_plugin_dir(profile):
    from providers import list_providers

    assert type(profile).__name__ == "AMDTokenLabProfile"
    assert profile.name == "amd-tokenlab"
    assert "amd-tokenlab" in {p.name for p in list_providers()}


def test_profile_metadata(profile):
    assert profile.display_name == "AMD Token Lab"
    assert profile.base_url == "https://api.tokenlab.amd.com/v1"
    assert profile.api_mode == "chat_completions"
    assert profile.auth_type == "api_key"
    assert profile.signup_url == "https://notebooks.amd.com/tokenlab"
    assert profile.models_dev_id == "amd-tokenlab"
    assert profile.env_vars == ("AMD_TOKENLAB_API_KEY", "AMD_TOKENLAB_BASE_URL")
    assert profile.fallback_models[0] == "DeepSeek-V4.1-Flash"
    assert "MiniCPM-V-4.7-1B" not in profile.fallback_models


# ── Aliases, credentials, models.dev overlay ─────────────────────────────────


def test_aliases_resolve(monkeypatch):
    from hermes_cli.auth import resolve_provider
    from hermes_cli.models import normalize_provider

    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-test-key")
    for alias in ("amd-tokenlab", "amd-token-lab"):
        assert resolve_provider(alias) == "amd-tokenlab"
        assert normalize_provider(alias) == "amd-tokenlab"


def test_does_not_claim_unrelated_tokenlab_id():
    """models.dev has a different provider whose id is ``tokenlab`` (api.tokenlab.sh)."""
    from hermes_cli.models import normalize_provider
    from hermes_cli.providers import normalize_provider as providers_normalize

    assert normalize_provider("tokenlab") != "amd-tokenlab"
    assert providers_normalize("tokenlab") != "amd-tokenlab"


def test_credentials_and_base_url_override(monkeypatch):
    from hermes_cli.auth import resolve_api_key_provider_credentials

    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-secret")
    monkeypatch.setenv("AMD_TOKENLAB_BASE_URL", "https://tokenlab.example/v1")

    creds = resolve_api_key_provider_credentials("amd-tokenlab")
    assert creds["provider"] == "amd-tokenlab"
    assert creds["api_key"] == "tokenlab-secret"
    assert creds["base_url"] == "https://tokenlab.example/v1"


def test_credentials_default_base_url(monkeypatch):
    from hermes_cli.auth import resolve_api_key_provider_credentials

    monkeypatch.setenv("AMD_TOKENLAB_API_KEY", "tokenlab-secret")
    creds = resolve_api_key_provider_credentials("amd-tokenlab")
    assert creds["base_url"] == "https://api.tokenlab.amd.com/v1"


def test_models_dev_definition_keeps_base_url_override(monkeypatch):
    """models.dev lists amd-tokenlab without a base-URL variable; the overlay supplies it."""
    from types import SimpleNamespace

    from hermes_cli import providers as providers_mod

    info = SimpleNamespace(name="AMD Token Lab", env=("AMD_TOKENLAB_API_KEY",),
                           api="https://api.tokenlab.amd.com/v1", doc="https://notebooks.amd.com/tokenlab")
    monkeypatch.setattr(providers_mod, "_models_dev_info",
                        lambda canonical, allow_network=True: info if canonical == "amd-tokenlab" else None)

    for name in ("amd-tokenlab", "amd-token-lab"):
        pdef = providers_mod.get_provider(name)
        assert pdef is not None
        assert pdef.id == "amd-tokenlab"
        assert pdef.transport == "openai_chat"
        assert pdef.base_url == "https://api.tokenlab.amd.com/v1"
        assert pdef.base_url_env_var == "AMD_TOKENLAB_BASE_URL"
        assert pdef.api_key_env_vars == ("AMD_TOKENLAB_API_KEY",)


# ── Model catalog ────────────────────────────────────────────────────────────


def test_catalog_prefers_live_fetch(monkeypatch, profile):
    from hermes_cli.models import provider_model_ids

    monkeypatch.setattr("hermes_cli.auth.resolve_api_key_provider_credentials", lambda provider_id: dict(_CREDS))
    monkeypatch.setattr(profile, "fetch_models", lambda *, api_key=None, base_url=None, timeout=8.0: [
        "DeepSeek-V4.1-Flash", "Brand-New-Model"])

    result = provider_model_ids("amd-tokenlab")
    assert result[: len(profile.fallback_models)] == list(profile.fallback_models)
    assert result[len(profile.fallback_models):] == ["Brand-New-Model"]


def test_catalog_falls_back_to_curated_models(monkeypatch, profile):
    from hermes_cli.models import provider_model_ids

    monkeypatch.setattr("hermes_cli.auth.resolve_api_key_provider_credentials", lambda provider_id: dict(_CREDS))
    monkeypatch.setattr(profile, "fetch_models", lambda *, api_key=None, base_url=None, timeout=8.0: None)

    assert provider_model_ids("amd-token-lab") == list(profile.fallback_models)


def test_live_fetch_drops_router_endpoints(monkeypatch, profile):
    from providers.base import ProviderProfile

    monkeypatch.setattr(ProviderProfile, "fetch_models", lambda self, **kw: [
        "DeepSeek-V4.1-Flash", "Clef", "d3", "d3-flash", "Qwen3.8-27B"])
    assert profile.fetch_models(api_key="k") == ["DeepSeek-V4.1-Flash", "Qwen3.8-27B"]

    monkeypatch.setattr(ProviderProfile, "fetch_models", lambda self, **kw: None)
    assert profile.fetch_models(api_key="k") is None


def test_model_normalization_strips_provider_prefixes():
    from hermes_cli.model_normalize import normalize_model_for_provider

    model = "DeepSeek-V4.1-Flash"
    assert normalize_model_for_provider(model, "amd-tokenlab") == model
    assert normalize_model_for_provider(f"amd-tokenlab/{model}", "amd-tokenlab") == model
    assert normalize_model_for_provider(f"amd-token-lab/{model}", "amd-tokenlab") == model
    assert normalize_model_for_provider(f"amd-token-lab/{model}", "amd-token-lab") == model
    assert normalize_model_for_provider(f"deepseek-ai/{model}", "amd-tokenlab") == f"deepseek-ai/{model}"


# ── Reasoning effort ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(("effort", "expected"), [
    ("minimal", "minimal"), ("low", "low"), ("medium", "medium"), ("high", "high"),
    ("xhigh", "xhigh"), ("max", "max"), ("ultra", "max"),
])
def test_deepseek_sends_effort_verbatim(profile, effort, expected):
    for model in ("DeepSeek-V4.1-Flash", "DeepSeek-V4-Flash"):
        assert _wire(profile, model, {"enabled": True, "effort": effort}) == ({}, {"reasoning_effort": expected})


@pytest.mark.parametrize(("effort", "expected"), [
    ("minimal", "low"), ("low", "low"), ("medium", "medium"), ("high", "medium"),
    ("xhigh", "xhigh"), ("max", "xhigh"), ("ultra", "xhigh"),
])
def test_qwen_effort_clamps_to_served_levels(profile, effort, expected):
    """Qwen3.8 on Token Lab answers 400 to ``minimal``/``high``/``max``; requests clamp to the nearest weaker level."""
    assert _wire(profile, "Qwen3.8-27B", {"enabled": True, "effort": effort}) == ({}, {"reasoning_effort": expected})


def test_reasoning_off_and_unset(profile):
    for model in ("DeepSeek-V4.1-Flash", "Qwen3.8-27B"):
        assert _wire(profile, model, {"enabled": False}) == ({}, {"reasoning_effort": "none"})
        assert _wire(profile, model, {"enabled": True, "effort": "none"}) == ({}, {"reasoning_effort": "none"})
        # Unset effort: the server default applies.
        assert _wire(profile, model, None) == ({}, {})
        assert _wire(profile, model, {"enabled": True}) == ({}, {})


def test_models_without_known_levels_get_no_effort(profile):
    for model in ("Gemma-4-31B-IT", "MiniCPM-V-4.7-35B-A3B", "MiniCPM5-2B", "Brand-New-Model"):
        assert profile.supported_reasoning_efforts(model) is None
        assert _wire(profile, model, {"enabled": True, "effort": "high"}) == ({}, {})
        assert _wire(profile, model, {"enabled": False}) == ({}, {})


def test_effort_levels_match_with_a_copied_prefix(profile):
    assert _wire(profile, "amd-tokenlab/Qwen3.8-27B", {"enabled": True, "effort": "high"}) == (
        {}, {"reasoning_effort": "medium"})


def test_setup_effort_step_offers_only_served_levels(profile):
    assert profile.setup_reasoning_efforts("DeepSeek-V4.1-Flash") == _ALL_LEVELS
    assert profile.setup_reasoning_efforts("Qwen3.8-27B") == ("low", "medium", "xhigh")
    # () = no reasoning control: the effort step is skipped for models with unverified levels.
    assert profile.setup_reasoning_efforts("Gemma-4-31B-IT") == ()


def test_setup_effort_step_wiring():
    from hermes_cli.main_provider_setup import _main_model_reasoning_efforts

    assert _main_model_reasoning_efforts("Qwen3.8-27B", "amd-tokenlab") == ["low", "medium", "xhigh"]
    assert _main_model_reasoning_efforts("DeepSeek-V4-Flash", "amd-tokenlab") == list(_ALL_LEVELS)
    assert _main_model_reasoning_efforts("MiniCPM5-2B", "amd-tokenlab") is None


@pytest.mark.parametrize(("model", "effort", "expected"), [
    ("Qwen3.8-27B", "high", "medium"),
    ("Qwen3.8-27B", "ultra", "xhigh"),
    ("DeepSeek-V4.1-Flash", "ultra", "max"),
])
def test_transport_emits_top_level_reasoning_effort(profile, model, effort, expected):
    from agent.transports.chat_completions import ChatCompletionsTransport

    kwargs = ChatCompletionsTransport().build_kwargs(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        tools=None,
        provider_profile=profile,
        reasoning_config={"enabled": True, "effort": effort},
        base_url="https://api.tokenlab.amd.com/v1",
        provider_name="amd-tokenlab",
    )
    assert kwargs["reasoning_effort"] == expected
    assert "reasoning" not in kwargs.get("extra_body", {})


def test_transport_omits_effort_for_unverified_models(profile):
    from agent.transports.chat_completions import ChatCompletionsTransport

    kwargs = ChatCompletionsTransport().build_kwargs(
        model="Gemma-4-31B-IT",
        messages=[{"role": "user", "content": "ping"}],
        tools=None,
        provider_profile=profile,
        reasoning_config={"enabled": True, "effort": "high"},
        base_url="https://api.tokenlab.amd.com/v1",
        provider_name="amd-tokenlab",
    )
    assert "reasoning_effort" not in kwargs
    assert "reasoning" not in kwargs.get("extra_body", {})


def test_qwen4_uses_its_own_effort_levels_and_is_curated(profile):
    """Qwen4-35B-A3B's thinking levels are off/low/high/xhigh; other requests clamp onto them."""
    assert "Qwen4-35B-A3B" in profile.fallback_models
    assert profile.setup_reasoning_efforts("Qwen4-35B-A3B") == ("low", "high", "xhigh")
    for effort, expected in (("minimal", "low"), ("low", "low"), ("medium", "low"), ("high", "high"),
                             ("xhigh", "xhigh"), ("max", "xhigh"), ("ultra", "xhigh")):
        assert _wire(profile, "Qwen4-35B-A3B", {"enabled": True, "effort": effort}) == ({}, {"reasoning_effort": expected})
    assert _wire(profile, "Qwen4-35B-A3B", {"enabled": False}) == ({}, {"reasoning_effort": "none"})
