from pathlib import Path
from unittest.mock import patch

import pandas as pd

import group16_program as launcher
from inspection.data import discover_categories
from inspection.preparation import manifest_identity


def category(root, name):
    for relative in ("train/good", "test/good", "test/defect", "ground_truth/defect"):
        folder = root/name/relative
        folder.mkdir(parents=True)
        (folder/"000.png").touch()


def test_discovery_direct_nested_and_invalid(tmp_path):
    assert not discover_categories(tmp_path/"missing")
    invalid = tmp_path/"invalid"/"train"/"good"
    invalid.mkdir(parents=True)
    category(tmp_path, "bottle")
    category(tmp_path/"mvtec_anomaly_detection", "toothbrush")
    category(tmp_path, ".hidden")
    assert discover_categories(tmp_path) == {"bottle":tmp_path,
                                               "toothbrush":tmp_path/"mvtec_anomaly_detection"}


def test_compatibility_identity_includes_masks():
    row = dict(image="path", pixel_sha256="pixels", mask="mask", mask_sha256="a",
               height=224, width=224, split="test")
    first = pd.DataFrame([row])
    second = pd.DataFrame([dict(row, mask_sha256="b")])
    assert manifest_identity(first) != manifest_identity(second)


def test_cpu_default_does_not_probe_cuda(monkeypatch):
    monkeypatch.setattr(launcher, "RUN_ON_GPU", False)
    with patch.object(launcher, "prepare_environment", return_value=Path("python")) as install,          patch.object(launcher.subprocess, "run") as probe:
        assert launcher.resolve_device({}) == (Path("python"), "cpu", "")
        probe.assert_not_called()
        install.assert_called_once_with("cpu", {})


def test_requested_gpu_falls_back_when_no_gpu(monkeypatch):
    monkeypatch.setattr(launcher, "RUN_ON_GPU", True)
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    with patch.object(launcher, "prepare_environment", return_value=Path("python")) as install,          patch.object(launcher.subprocess, "run", side_effect=FileNotFoundError):
        python, device, warning = launcher.resolve_device({})
        assert python == Path("python") and device == "cpu" and warning
        install.assert_called_once_with("cpu", {})
