import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.bootstrap.cli import apply_args_to_config, build_parser
from src.config.config import AppConfig, ModelPaths
from src.core._deepstream_element_config import configure_infer_elements
from src.core.deepstream_processor import DeepStreamProcessor


class _Element:
    def __init__(self) -> None:
        self.properties = {}

    def set_property(self, name, value) -> None:
        self.properties[name] = value


@pytest.mark.parametrize("crop_pose", [False, True])
def test_explicit_engine_overrides_are_scoped_to_correct_gie(tmp_path, crop_pose):
    arguments = ["--device", "cuda"]
    for role in ("pose_model", "helmet_model"):
        path = tmp_path / (role + ".engine")
        path.write_bytes(b"fixture")
        arguments.extend(["--" + role.replace("_", "-"), str(path)])
    processor = DeepStreamProcessor.__new__(DeepStreamProcessor)
    processor.config = apply_args_to_config(build_parser().parse_args(arguments), AppConfig())
    processor._crop_pose_enabled = crop_pose
    processor._resolve_pphuman_infer_config = lambda: Path("unused.txt")
    processor._set_optional_property = lambda element, name, value: element.set_property(name, value)
    primary, helmet, pose = _Element(), _Element(), _Element() if crop_pose else None
    processor._configure_infer_elements(primary, helmet, None, 1, pose)
    assert helmet.properties["model-engine-file"] == str(tmp_path / "helmet_model.engine")
    assert (pose if crop_pose else primary).properties["model-engine-file"] == str(tmp_path / "pose_model.engine")
    if crop_pose:
        assert "model-engine-file" not in primary.properties
    # 같은 프로세스에서 기본 설정으로 만든 새 파이프라인에 이전 명시 경로가 남지 않아야 한다.
    processor.config = SimpleNamespace(models=ModelPaths())
    primary, helmet = _Element(), _Element()
    processor._configure_infer_elements(primary, helmet, None, 1)
    assert "model-engine-file" not in primary.properties and "model-engine-file" not in helmet.properties


@pytest.mark.parametrize("use_budget,expected_interval", [(False, 0), (True, 1)])
def test_product_primary_budget_preserves_helmet_and_default(
    monkeypatch, use_budget, expected_interval
):
    monkeypatch.delenv("DS_PRIMARY_INTERVAL", raising=False)
    monkeypatch.delenv("DS_HELMET_INTERVAL", raising=False)
    if use_budget:
        path = Path(__file__).parents[1] / "config/edge-orchestration/inference-budget.example.json"
        for key, value in json.loads(path.read_text()).items():
            monkeypatch.setenv(key, value)
    primary, helmet = _Element(), _Element()
    configure_infer_elements(
        nvinfer=primary, helmet_infer=helmet, pphuman_infer=None, n_cams=1,
        infer_config=Path("primary.txt"), helmet_infer_config=Path("helmet.txt"),
        pphuman_infer_config=Path("unused.txt"),
        env_int=lambda name, default: int(os.environ.get(name, default)),
        set_property_optional=lambda element, name, value: element.set_property(name, value),
    )
    # 입력 FPS를 강제하지 않고 기존 primary 간격만 바꾸며 helmet 기본값은 유지한다.
    assert primary.properties["interval"] == expected_interval
    assert primary.properties["batch-size"] == 1
    assert helmet.properties["interval"] == 1


def test_sgie_batch_sizes_are_independent_from_camera_batch(monkeypatch) -> None:
    primary = _Element()
    pose = _Element()
    appearance = _Element()
    helmet = _Element()
    monkeypatch.setenv("DS_POSE_SGIE_BATCH_SIZE", "4")
    monkeypatch.setenv("DS_PPHUMAN_SGIE_BATCH_SIZE", "8")
    monkeypatch.setenv("DS_HELMET_SGIE_BATCH_SIZE", "2")
    monkeypatch.setenv("DS_PRIMARY_INTERVAL", "1")
    monkeypatch.setenv("DS_CROP_PERSON_INTERVAL", "0")

    configure_infer_elements(
        nvinfer=primary,
        pose_infer=pose,
        pphuman_infer=appearance,
        helmet_infer=helmet,
        n_cams=3,
        infer_config=Path("primary.txt"),
        pose_infer_config=Path("pose.txt"),
        pphuman_infer_config=Path("appearance.txt"),
        helmet_infer_config=Path("helmet.txt"),
        env_int=lambda name, default: int(__import__("os").environ.get(name, default)),
        set_property_optional=lambda element, name, value: element.set_property(name, value),
        primary_interval_env_name="DS_CROP_PERSON_INTERVAL",
    )

    assert primary.properties["batch-size"] == 3
    assert primary.properties["interval"] == 0
    assert pose.properties["batch-size"] == 4
    assert appearance.properties["batch-size"] == 8
    assert helmet.properties["batch-size"] == 2


def test_sgie_batch_size_defaults_match_current_static_engines() -> None:
    pose = _Element()
    appearance = _Element()
    helmet = _Element()

    configure_infer_elements(
        nvinfer=None,
        pose_infer=pose,
        pphuman_infer=appearance,
        helmet_infer=helmet,
        n_cams=3,
        infer_config=Path("primary.txt"),
        pose_infer_config=Path("pose.txt"),
        pphuman_infer_config=Path("appearance.txt"),
        helmet_infer_config=Path("helmet.txt"),
        env_int=lambda name, default: default,
        set_property_optional=lambda element, name, value: element.set_property(name, value),
    )

    assert pose.properties["batch-size"] == 1
    assert appearance.properties["batch-size"] == 1
    assert helmet.properties["batch-size"] == 1
