"""Unit tests for how the served model is chosen: Settings' model-source
fields and TilePredictor._load_model's priority (run_id > model_name > run_name).

MLflow is never contacted: the run_id resolvers, the run lookup, and the
artifact/model loading helpers are all patched, so these tests only check
which source wins and what gets recorded in model_info.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import api.predictor as predictor_module
from api.config import Settings
from api.predictor import TilePredictor

MODEL_SOURCE_ENV = ("API_RUN_ID", "API_MODEL_NAME", "API_RUN_NAME")


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """Isolate Settings from the developer's shell env and the repo's .env file."""
    for name in MODEL_SOURCE_ENV:
        monkeypatch.delenv(name, raising=False)
    # Settings reads env_file=".env" relative to the cwd.
    monkeypatch.chdir(tmp_path)
    return monkeypatch


def test_settings_reads_api_run_id(clean_env):
    clean_env.setenv("API_RUN_ID", "abc123")

    settings = Settings()

    assert settings.run_id == "abc123"
    assert settings.has_model_source


def test_settings_run_id_alone_is_a_model_source(clean_env):
    assert Settings(run_id="abc123").has_model_source


def test_settings_without_any_source(clean_env):
    assert not Settings().has_model_source


# ─────────────────────────────────────────────────────────────────────────────
# TilePredictor._load_model
# ─────────────────────────────────────────────────────────────────────────────

class _Calls:
    """Records which resolution path _load_model took."""

    def __init__(self):
        self.get_run: list[str] = []
        self.registry: list[str] = []
        self.run_name: list[str] = []
        self.loaded_run_ids: list[str] = []


@pytest.fixture
def loader(monkeypatch):
    """A bare TilePredictor (as from_mlflow builds it) with every MLflow touchpoint patched.

    Returns (loader, calls). The registry resolves to "registry-run" and the
    run-name lookup to "name-run", so each test can tell which path was used.
    """
    calls = _Calls()

    monkeypatch.setattr(predictor_module.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(predictor_module.mlflow, "get_run", lambda run_id: calls.get_run.append(run_id))

    def run_id_from_registry(self, model_ref):
        calls.registry.append(model_ref)
        return "registry-run"

    def run_id_from_name(self, run_name):
        calls.run_name.append(run_name)
        return "name-run"

    def load_model_from_run(self, run_id, client):
        calls.loaded_run_ids.append(run_id)
        return SimpleNamespace(num_classes=2)

    monkeypatch.setattr(TilePredictor, "_run_id_from_registry", run_id_from_registry)
    monkeypatch.setattr(TilePredictor, "_run_id_from_name", run_id_from_name)
    monkeypatch.setattr(TilePredictor, "_resolve_local_artifacts", lambda self, run_id: (None, None))
    monkeypatch.setattr(TilePredictor, "_load_model_from_run", load_model_from_run)
    monkeypatch.setattr(TilePredictor, "_load_run_config", lambda self, run_id, artifact_dir=None: {})
    monkeypatch.setattr(predictor_module.mlflow, "MlflowClient", lambda: None)

    bare = TilePredictor.__new__(TilePredictor)
    bare.device = torch.device("cpu")
    bare.tracking_uri = "http://mlflow.invalid"
    bare.experiment_name = "image_classifier"
    bare.artifact_root = None
    return bare, calls


def test_run_id_wins_over_model_name_and_run_name(loader):
    bare, calls = loader

    _, info = bare._load_model(model_name="TransferLearning/30", run_name="some-run", run_id="abc123")

    assert info["run_id"] == "abc123"
    assert info["source"] == "run_id:abc123"
    assert calls.get_run == ["abc123"]
    assert calls.registry == []
    assert calls.run_name == []
    assert calls.loaded_run_ids == ["abc123"]


def test_model_name_used_when_no_run_id(loader):
    bare, calls = loader

    _, info = bare._load_model(model_name="TransferLearning/30", run_name="some-run")

    assert info["run_id"] == "registry-run"
    assert info["source"] == "registry:TransferLearning/30"
    assert calls.registry == ["TransferLearning/30"]
    assert calls.run_name == []
    assert calls.get_run == []


def test_run_name_used_when_it_is_the_only_source(loader):
    bare, calls = loader

    _, info = bare._load_model(model_name="", run_name="some-run")

    assert info["run_id"] == "name-run"
    assert info["source"] == "run_name:some-run"
    assert calls.run_name == ["some-run"]


def test_no_source_raises(loader):
    bare, _ = loader

    with pytest.raises(ValueError, match="No model source specified"):
        bare._load_model(model_name="", run_name="", run_id="")


def test_unknown_run_id_fails_before_loading_anything(loader, monkeypatch):
    bare, calls = loader

    def missing_run(run_id):
        raise LookupError(f"Run '{run_id}' not found")

    monkeypatch.setattr(predictor_module.mlflow, "get_run", missing_run)

    with pytest.raises(LookupError, match="not found"):
        bare._load_model(model_name="TransferLearning/30", run_name="", run_id="nope")
    assert calls.loaded_run_ids == []
    assert calls.registry == []


# ─────────────────────────────────────────────────────────────────────────────
# TilePredictor.from_mlflow
# ─────────────────────────────────────────────────────────────────────────────

class _StubModel(nn.Module):
    num_classes = 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], self.num_classes)


def test_from_mlflow_passes_run_id_to_the_loader(monkeypatch):
    received = {}

    def fake_load_model(self, model_name, run_name, run_id=""):
        received.update(model_name=model_name, run_name=run_name, run_id=run_id)
        return _StubModel(), {
            "source": f"run_id:{run_id}",
            "run_id": run_id,
            "class_names": ["A", "B"],
            "crop_size": 32,
            "in_channels": 3,
        }

    monkeypatch.setattr(TilePredictor, "_load_model", fake_load_model)

    predictor = TilePredictor.from_mlflow(model_name="TransferLearning/30", run_id="abc123")

    assert received == {"model_name": "TransferLearning/30", "run_name": "", "run_id": "abc123"}
    assert predictor.model_info["run_id"] == "abc123"
