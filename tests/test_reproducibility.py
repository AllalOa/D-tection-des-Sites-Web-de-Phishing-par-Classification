import hashlib
import json
import socket

import numpy as np
import pytest

from scripts.prepare_dataset import create_dataset_manifest
from src.research.advanced_models.evaluator import (
    holm_adjust,
    paired_host_brier_comparison,
)
from src.research.psl import decompose_domain


def test_manifest_records_observed_checksums_and_schema(tmp_path):
    raw_path = tmp_path / "raw.csv"
    raw_path.write_text("URL\nhttps://one.example/\nhttps://two.example/\n", encoding="utf-8")
    features_path = tmp_path / "features.csv"
    features_path.write_text(
        "URL,phishing,URLLength\nhttps://one.example/,0,20\nhttps://two.example/,1,21\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"

    manifest = create_dataset_manifest(raw_path, features_path, manifest_path)
    persisted = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest == persisted
    assert manifest["raw"]["sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert manifest["features"]["sha256"] == hashlib.sha256(features_path.read_bytes()).hexdigest()
    assert manifest["features"]["columns"] == ["URL", "phishing", "URLLength"]
    assert manifest["features"]["class_counts"] == {"0": 1, "1": 1}
    assert manifest["raw"]["filename"] == raw_path.name
    assert manifest["features"]["filename"] == features_path.name
    assert "path" not in manifest["raw"]
    assert manifest["dataset"]["origin_verified"] is False


def test_manifest_fails_explicitly_when_an_input_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset inputs not found"):
        create_dataset_manifest(tmp_path / "absent.csv", tmp_path / "features.csv")


def test_paired_host_comparison_bootstraps_hosts_and_reports_sign_test():
    y = np.zeros(12, dtype=int)
    reference = np.full(12, 0.8)
    candidate = np.full(12, 0.2)
    hosts = np.repeat([f"host-{i}" for i in range(6)], 2)

    result = paired_host_brier_comparison(
        y, reference, candidate, hosts, n_boot=500, seed=13
    )

    assert result["n_hosts"] == 6
    assert result["mean_candidate_minus_reference_brier"] < 0
    assert result["ci_95_upper"] < 0
    assert result["sign_test_p_value"] == pytest.approx(0.03125)
    assert result["random_state"] == 13


def test_paired_host_comparison_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="même longueur"):
        paired_host_brier_comparison(
            np.array([0, 1]), np.array([0.1]), np.array([0.2, 0.8]), np.array(["a", "b"])
        )


def test_holm_adjustment_preserves_original_order_and_controls_family():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]) == []


def test_psl_decomposition_does_not_open_network_connections(monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("PSL parsing attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    assert decompose_domain("login.example.co.uk").domain == "example.co.uk"
