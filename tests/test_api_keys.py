"""
Tests for the safe half of the API key module. api_keys.py holds no real
key material and is meant to be committed, so it gets normal regression
coverage. _secrets.py is git-ignored and untested here — see
EXERCISE_ANSWER_KEYS.md if you want to add coverage for it later using a
throwaway copy of the file (never test against your real one).
"""

import pytest

from paii import api_keys


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    # Each test gets an empty in-memory cache and no relevant env vars,
    # regardless of what other tests or a real local setup left behind.
    monkeypatch.setattr(api_keys, "_unlocked", {})
    for env_var in api_keys._ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)


def test_get_raises_missing_key_error_with_setup_instructions():
    with pytest.raises(api_keys.MissingAPIKeyError, match="forgot to insert"):
        api_keys.get("openai")


def test_get_falls_back_to_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert api_keys.get("openai") == "sk-from-env"


def test_unlocked_cache_takes_priority_over_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    api_keys._unlocked["openai"] = "sk-from-unlock"
    assert api_keys.get("openai") == "sk-from-unlock"


def test_unknown_provider_still_checks_a_derived_env_var(monkeypatch):
    monkeypatch.setenv("SOMEPROVIDER_API_KEY", "sk-custom")
    assert api_keys.get("someprovider") == "sk-custom"
