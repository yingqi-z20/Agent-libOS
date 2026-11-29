from dataclasses import replace
from pathlib import Path

import pytest

from agent_libos.api.tui import _host_profiles
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.llm.user_profiles import UserLLMProfileStore
from agent_libos.models.exceptions import ValidationError


def test_tui_loads_user_models_before_open_without_altering_host_config(tmp_path, monkeypatch):
    project = tmp_path / "code"
    project.mkdir()
    store = UserLLMProfileStore(tmp_path / "profiles.json")
    profile = replace(DEFAULT_CONFIG.llm.profiles["default"], model="local-model")
    store.save({"local": profile})
    monkeypatch.setattr("agent_libos.api.tui.UserLLMProfileStore", lambda **kwargs: store)
    effective = _host_profiles(DEFAULT_CONFIG, project)
    assert effective.llm.profiles["local"].model == "local-model"
    assert "local" not in DEFAULT_CONFIG.llm.profiles
    store.save({"default": profile})
    with pytest.raises(ValidationError, match="conflicts"):
        _host_profiles(DEFAULT_CONFIG, project)


def test_project_writable_profile_file_cannot_configure_provider(tmp_path: Path, monkeypatch):
    store = UserLLMProfileStore(tmp_path / "profiles.json")
    store.path.write_text("untrusted profile", encoding="utf-8")
    monkeypatch.setattr("agent_libos.api.tui.UserLLMProfileStore", lambda **kwargs: store)
    assert _host_profiles(DEFAULT_CONFIG, tmp_path) is DEFAULT_CONFIG
