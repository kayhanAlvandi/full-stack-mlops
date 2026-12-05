"""Tests for compute_predictions_references.main(): which model source it hands
to TilePredictor.from_mlflow, and that --run-id overrides the API_* env.

main() imports api.predictor lazily, so a fake module is put in sys.modules
under that name. That keeps this file torch/mlflow-free, like the rest of
tests/monitoring/unit. DBLogger and the two compute_* steps are replaced with
recorders; the DB-facing behavior is covered in tests/monitoring/db/.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

import monitoring.compute_predictions_references as cpr

API_ENV = ("API_RUN_ID", "API_MODEL_NAME", "API_RUN_NAME", "API_ARTIFACT_ROOT", "API_DB_URI")


class _FakeDBLogger:
    def __init__(self, db_uri):
        self.db_uri = db_uri

    def connect(self):
        pass

    def close(self):
        pass


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Return run(argv, **env) -> recorded calls, with every external dependency stubbed."""
    for name in API_ENV:
        monkeypatch.delenv(name, raising=False)
    # Settings reads env_file=".env" relative to the cwd; keep the repo's out.
    monkeypatch.chdir(tmp_path)

    calls = SimpleNamespace(from_mlflow=None, val=None, benchmark=None)

    class FakeTilePredictor:
        @classmethod
        def from_mlflow(cls, **kwargs):
            calls.from_mlflow = kwargs
            run_id = kwargs["run_id"] or "resolved-from-config"
            source = f"run_id:{run_id}" if kwargs["run_id"] else f"registry:{kwargs['model_name']}"
            return SimpleNamespace(model_info={"run_id": run_id, "source": source})

    fake_module = ModuleType("api.predictor")
    fake_module.TilePredictor = FakeTilePredictor
    monkeypatch.setitem(sys.modules, "api.predictor", fake_module)

    monkeypatch.setattr(cpr, "DBLogger", _FakeDBLogger)
    monkeypatch.setattr(
        cpr, "compute_val_reference",
        lambda predictor, db_logger, run_id, source: setattr(calls, "val", (run_id, source)),
    )
    monkeypatch.setattr(
        cpr, "compute_benchmark_reference",
        lambda predictor, db_logger, run_id: setattr(calls, "benchmark", run_id),
    )

    def run(argv: list[str], **env: str) -> SimpleNamespace:
        env.setdefault("API_DB_URI", "postgresql://user:pw@db:5432/test")
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(sys, "argv", ["compute_predictions_references", *argv])
        cpr.main()
        return calls

    return run


def test_run_id_flag_overrides_model_name_from_env(run_main, capsys):
    calls = run_main(["--run-id", "abc123"], API_MODEL_NAME="TransferLearningClassifier/30")

    assert calls.from_mlflow["run_id"] == "abc123"
    assert calls.val == ("abc123", "run_id:abc123")
    assert calls.benchmark == "abc123"
    out = capsys.readouterr().out
    assert "--run-id abc123 overrides API_MODEL_NAME=TransferLearningClassifier/30" in out


def test_run_id_flag_overrides_api_run_id_from_env(run_main, capsys):
    calls = run_main(["--run-id", "abc123"], API_RUN_ID="old-run")

    assert calls.from_mlflow["run_id"] == "abc123"
    assert "overrides API_RUN_ID=old-run" in capsys.readouterr().out


def test_api_run_id_env_used_without_flag(run_main, capsys):
    calls = run_main([], API_RUN_ID="env-run", API_MODEL_NAME="TransferLearningClassifier/30")

    assert calls.from_mlflow["run_id"] == "env-run"
    assert "overrides" not in capsys.readouterr().out


def test_model_name_from_env_without_any_run_id(run_main):
    calls = run_main([], API_MODEL_NAME="TransferLearningClassifier/30")

    assert calls.from_mlflow["run_id"] == ""
    assert calls.from_mlflow["model_name"] == "TransferLearningClassifier/30"
    assert calls.val == ("resolved-from-config", "registry:TransferLearningClassifier/30")


def test_run_id_flag_alone_is_enough(run_main, capsys):
    calls = run_main(["--run-id", "abc123"])

    assert calls.from_mlflow["run_id"] == "abc123"
    assert "overrides" not in capsys.readouterr().out


def test_no_model_source_exits_before_loading(run_main, capsys):
    calls = run_main([])

    assert calls.from_mlflow is None
    assert "No model source configured" in capsys.readouterr().out


def test_artifact_root_is_passed_to_the_loader(run_main):
    calls = run_main(["--run-id", "abc123"], API_ARTIFACT_ROOT="/mnt/mlruns")

    assert calls.from_mlflow["artifact_root"] == "/mnt/mlruns"


def test_target_val_skips_benchmark(run_main):
    calls = run_main(["--run-id", "abc123", "--target", "val"])

    assert calls.val == ("abc123", "run_id:abc123")
    assert calls.benchmark is None
