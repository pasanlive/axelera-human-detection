"""Unit tests for Voyager SDK 1.10.0 compatibility & optimizations."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import yaml

from src.utils.hw_diag import (
    AXELERA_DRIVER_MODULES,
    check_driver_sdk_compatibility,
    find_aipu_device_nodes,
)
from src.voyager.network_builder import NetworkSpec
from src.voyager.sdk import parse_sdk_version
from src.voyager.stream_runtime import (
    VoyagerRuntime,
    _has_compiled_model_artifacts,
    resolve_aipu_tuning,
)


def test_parse_sdk_version():
    assert parse_sdk_version("1.10.0") == (1, 10, 0)
    assert parse_sdk_version("1.10.1-rc2") == (1, 10, 1)
    assert parse_sdk_version("v1.6.0") == (1, 6, 0)
    assert parse_sdk_version("2.0") == (2, 0, 0)
    assert parse_sdk_version(None) is None
    assert parse_sdk_version("invalid") is None


def test_resolve_aipu_tuning_sdk_version_aware():
    t_19 = resolve_aipu_tuning({"double_buffer": "auto", "num_children": "auto"}, sdk_ver=(1, 9, 0))
    assert t_19["double_buffer"] is False
    assert t_19["num_children"] == 1
    assert t_19["queue_max_buffers"] == 1
    assert t_19["use_dmabuf"] is False
    assert t_19["disable_opencl"] is True

    t_110 = resolve_aipu_tuning({"double_buffer": "auto"}, sdk_ver=(1, 10, 0))
    assert t_110["double_buffer"] is False
    assert t_110["queue_max_buffers"] == 1

    t_override = resolve_aipu_tuning(
        {"double_buffer": True, "num_children": 2, "use_dmabuf": True, "disable_opencl": False},
        sdk_ver=(1, 9, 0),
    )
    assert t_override["double_buffer"] is True
    assert t_override["queue_max_buffers"] == 3
    assert t_override["num_children"] == 2
    assert t_override["use_dmabuf"] is True
    assert t_override["disable_opencl"] is False


def test_driver_sdk_compatibility_matrix():
    ok, _ = check_driver_sdk_compatibility("1.7.16", (1, 9, 0))
    assert ok is True

    ok_bad, msg = check_driver_sdk_compatibility("1.7.16", (1, 10, 0))
    assert ok_bad is False
    assert "1.8.0" in msg

    ok_old, msg_old = check_driver_sdk_compatibility("1.4.16", (1, 9, 0))
    assert ok_old is False
    assert "1.7.16" in msg_old


def test_compiled_model_artifacts_axmodel6_and_legacy(tmp_path: Path):
    # Legacy manifest.json
    d_legacy = tmp_path / "legacy"
    d_legacy.mkdir()
    (d_legacy / "manifest.json").write_text("{}")
    assert _has_compiled_model_artifacts(d_legacy) is True

    # SDK 1.10.0 AxModel 6.0 execution_plan.json
    d_plan = tmp_path / "axm6_plan"
    d_plan.mkdir()
    (d_plan / "execution_plan.json").write_text("{}")
    assert _has_compiled_model_artifacts(d_plan) is True

    # SDK 1.9 / 1.10 .axm & .axmodel archives
    d_axm = tmp_path / "axm6_bin"
    d_axm.mkdir()
    (d_axm / "model.axm").write_bytes(b"AXM6")
    assert _has_compiled_model_artifacts(d_axm) is True

    d_axmodel = tmp_path / "axmodel_bin"
    d_axmodel.mkdir()
    (d_axmodel / "model.axmodel").write_bytes(b"AXM")
    assert _has_compiled_model_artifacts(d_axmodel) is True

    # Empty dir
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    assert _has_compiled_model_artifacts(d_empty) is False


def test_missing_models_accepts_axmodel6_layouts(tmp_path: Path):
    build_root = tmp_path / "build"
    spec = NetworkSpec("yolov8spose")
    yaml_path = tmp_path / f"{spec.name}.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "pose_det": {"model_type": "POSE", "extra_kwargs": {"aipu_cores": 4, "max_compiler_cores": 4}},
                    "tracker": {"model_type": "CLASSICAL_CV"},
                }
            }
        )
    )

    rt = object.__new__(VoyagerRuntime)
    rt.build_root = build_root
    rt.networks_dir = tmp_path
    rt.vcfg = {}
    rt.aipu_cores = 4
    rt.low_latency = False

    # Initially missing
    assert rt.missing_models(spec, yaml_path) == ["pose_det/4"]

    # SDK 1.10.0 AxModel 6.0 execution_plan.json under <model>/4/
    core_dir = build_root / spec.name / "pose_det" / "4"
    core_dir.mkdir(parents=True)
    (core_dir / "execution_plan.json").write_text("{}")
    assert rt.missing_models(spec, yaml_path) == []

    # Flattened <model>/*.axm layout
    (core_dir / "execution_plan.json").unlink()
    (build_root / spec.name / "pose_det" / "pose_det.axm").write_bytes(b"AXM6")
    assert rt.missing_models(spec, yaml_path) == []


def test_hw_diag_driver_and_device_node_discovery():
    assert AXELERA_DRIVER_MODULES[0] == "axelera_aipu"
    assert "metis" in AXELERA_DRIVER_MODULES

    def fake_glob(pattern: str):
        mapping = {
            "/dev/metis*": ["/dev/metis-0-1-0"],
            "/dev/axelera*": ["/dev/axelera-0-1-0"],
            "/dev/axl*": [],
        }
        return mapping.get(pattern, [])

    with patch("src.utils.hw_diag.glob.glob", side_effect=fake_glob):
        nodes = find_aipu_device_nodes()
    assert nodes == ["/dev/axelera-0-1-0", "/dev/metis-0-1-0"]


def test_deploy_networks_filters_stock_zoo_tracker():
    from tools.deploy_networks import needed_specs

    cfg = {
        "models": {"face_recognizer": {"enabled": True}, "license_plate_recognizer": {"enabled": False}},
        "cameras": [{"id": "cam_01", "name": "Cam 1", "source": "rtsp://127.0.0.1/stream1"}],
    }
    specs = needed_specs(cfg)
    assert all(s.pose_model != "yolov5m-v7-coco-tracker" for s in specs)
    assert any(s.pose_model == "yolov8spose" for s in specs)
