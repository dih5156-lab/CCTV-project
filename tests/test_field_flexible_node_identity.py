"""4폴 현장 예비 보드 교체·스왑 유동 식별값(`machine_id`·`venv`·`template_dir`) 단위 테스트."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIELD_SETUP_DIR = REPO_ROOT / "deploy" / "field-setup"
KIT_DIR = REPO_ROOT / "deploy" / "jetson-acd"
PACKAGE_DIR = REPO_ROOT / "deploy" / "jetson-four-pole-package"
ENV_EXAMPLE = FIELD_SETUP_DIR / "site.env.example"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_default_site_env_preserves_backward_compatible_cli_and_defaults(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load_module("field_setup_flex_default", FIELD_SETUP_DIR / "field_setup.py")
    cfg = mod.load_site_config(ENV_EXAMPLE, base_env={"HOME": str(tmp_path)})

    for pole in mod.POLES:
        assert cfg.poles[pole].jetson_machine_id is None
        assert cfg.poles[pole].jetson_venv is None
        assert cfg.poles[pole].jetson_template_dir is None
    assert mod.build_node_machine_ids_arg(cfg) == ""
    assert mod.build_node_venvs_arg(cfg) == ""
    assert mod.build_node_template_dirs_arg(cfg) == ""

    assert mod.main(["install-jetson", "--env", str(ENV_EXAMPLE), "--pole", "a", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "--node-ips" in out
    assert "--node-machine-ids" not in out
    assert "--node-venvs" not in out
    assert "--node-template-dirs" not in out


def test_board_swap_and_spare_board_overrides_propagate_through_install_and_topology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    field_mod = _load_module("field_setup_flex_swap", FIELD_SETUP_DIR / "field_setup.py")
    install_mod = _load_module("four_pole_install_flex", PACKAGE_DIR / "install.py")

    # 시나리오: A와 C 실물 보드를 서로 바꿔 장착하고, B에는 새 예비 보드를 투입한다.
    c_mid = field_mod.DEFAULT_MACHINE_IDS["c"]
    a_mid = field_mod.DEFAULT_MACHINE_IDS["a"]
    spare_b_mid = "9" * 32

    site_env = tmp_path / "site.env"
    site_env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8")
        + f"\nJETSON_A_MACHINE_ID={c_mid}\n"
        + f"JETSON_B_MACHINE_ID={spare_b_mid}\n"
        + f"JETSON_C_MACHINE_ID={a_mid}\n"
        + "JETSON_A_VENV=cctv-ds71\n"
        + "JETSON_C_VENV=deepstream71\n"
        + "JETSON_A_TEMPLATE_DIR=product-four-c-01\n"
        + "JETSON_C_TEMPLATE_DIR=product-four-a-01\n",
        encoding="utf-8",
    )

    cfg = field_mod.load_site_config(site_env, base_env={"HOME": str(tmp_path)})
    assert field_mod.build_node_machine_ids_arg(cfg) == (
        f"jetson-a={c_mid},jetson-b={spare_b_mid},jetson-c={a_mid}"
    )
    assert field_mod.build_node_venvs_arg(cfg) == "jetson-a=cctv-ds71,jetson-c=deepstream71"
    assert field_mod.build_node_template_dirs_arg(cfg) == (
        "jetson-a=product-four-c-01,jetson-c=product-four-a-01"
    )

    assert field_mod.main(["show", "--env", str(site_env)]) == 0
    show_out = capsys.readouterr().out
    assert f"Overrides: machine_id={c_mid}, venv=cctv-ds71, template_dir=product-four-c-01" in show_out

    assert field_mod.main(["install-jetson", "--env", str(site_env), "--pole", "a", "--dry-run"]) == 0
    dry_out = capsys.readouterr().out
    assert f"--node-machine-ids jetson-a={c_mid},jetson-b={spare_b_mid},jetson-c={a_mid}" in dry_out
    assert "--node-venvs jetson-a=cctv-ds71,jetson-c=deepstream71" in dry_out
    assert "--node-template-dirs jetson-a=product-four-c-01,jetson-c=product-four-a-01" in dry_out

    # 격리된 최소 패키지·원본 제품 픽스처를 구성해 install.py 전체 봉인 및 정책 검증까지 실행한다.
    package = tmp_path / "pkg"
    source = tmp_path / "source-product"
    shutil.copytree(KIT_DIR, package / "kit", ignore=shutil.ignore_patterns("__pycache__"))

    judge_rel = install_mod.JUDGE
    real_judge = REPO_ROOT / "src" / "services" / "edge_auto_handoff.py"
    src_judge = source / judge_rel
    src_judge.parent.mkdir(parents=True)
    shutil.copy2(real_judge, src_judge)
    # auto_pole.py --check-policy가 import할 src 상위 모듈과 src/services 모듈을 원본 제품 픽스처에 복사한다.
    (source / "application/src").mkdir(parents=True, exist_ok=True)
    for top_py in (REPO_ROOT / "src").glob("*.py"):
        shutil.copy2(top_py, source / "application/src" / top_py.name)
    shutil.copytree(
        REPO_ROOT / "src/services",
        source / "application/src/services",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    overlay_judge = package / "overlay" / judge_rel
    overlay_judge.parent.mkdir(parents=True)
    shutil.copy2(real_judge, overlay_judge)

    product_py_files = sorted(
        p.relative_to(source / "application").as_posix()
        for p in (source / "application").rglob("*.py")
    )
    (source / "SHA256SUMS").write_text(
        "".join(
            f"{_sha256(source / 'application' / rel)}  application/{rel}\n"
            for rel in product_py_files
        ),
        encoding="utf-8",
    )
    (package / "RUNTIME_PY_SHA256SUMS").write_text(
        "".join(
            f"{_sha256(source / 'application' / rel)}  {rel}\n"
            for rel in product_py_files
        ),
        encoding="utf-8",
    )
    pkg_files = sorted(
        p.relative_to(package).as_posix()
        for p in package.rglob("*")
        if p.is_file() and p.name != "PACKAGE_SHA256SUMS"
    )
    (package / "PACKAGE_SHA256SUMS").write_text(
        "".join(f"{_sha256(package / rel)}  {rel}\n" for rel in pkg_files),
        encoding="utf-8",
    )

    monkeypatch.setattr(install_mod, "HERE", package)
    monkeypatch.setattr(install_mod, "OVERLAYS", (judge_rel,))

    dest = tmp_path / "installed-pole-a"
    # 선행 테스트(test_acd_handoff_configuration.py 등)가 test-4 기준 auto_pole/topology를 sys.modules에
    # 캐시해 둔 경우에도 install.py가 설치된 dest/kit 모듈을 새로 적재하도록 격리한다.
    cached_kit_modules = {k: sys.modules.pop(k, None) for k in ("auto_pole", "topology", "serve", "prepare_runtime", "prepare_auth")}
    try:
        result = install_mod.install(
            "jetson-a",
            source,
            dest,
            node_ips=install_mod.parse_node_ips(field_mod.build_node_ips_arg(cfg)),
            node_machine_ids=install_mod.parse_node_map(field_mod.build_node_machine_ids_arg(cfg)),
            node_venvs=install_mod.parse_node_map(field_mod.build_node_venvs_arg(cfg)),
            node_template_dirs=install_mod.parse_node_map(field_mod.build_node_template_dirs_arg(cfg)),
        )
    finally:
        for mod_name, prev in cached_kit_modules.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
    assert result["check_returncode"] == 0, result["check_stderr_tail"]
    assert result["check"]["status"] == "POLICY_OK"

    installed_kit = dest / "kit"
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=installed_kit, check=True)

    # 설치된 kit 모듈을 직접 로드해 topology / serve / prepare_runtime 경로가 일관되게 전환됐는지 확인한다.
    previous_modules = {k: sys.modules.get(k) for k in ("topology", "serve", "prepare_runtime", "prepare_auth")}
    monkeypatch.syspath_prepend(str(installed_kit))
    try:
        for mod_name in ("topology", "serve", "prepare_runtime", "prepare_auth"):
            sys.modules.pop(mod_name, None)
        inst_topology = _load_module("topology", installed_kit / "topology.py")
        inst_serve = _load_module("serve", installed_kit / "serve.py")
        inst_runtime = _load_module("prepare_runtime", installed_kit / "prepare_runtime.py")

        assert inst_topology.NODES["jetson-a"]["machine_id"] == c_mid
        assert inst_topology.NODES["jetson-b"]["machine_id"] == spare_b_mid
        assert inst_topology.NODES["jetson-c"]["machine_id"] == a_mid
        assert inst_topology.NODES["jetson-d"]["machine_id"] == field_mod.DEFAULT_MACHINE_IDS["d"]

        assert inst_topology.node_python("jetson-a", tmp_path) == tmp_path / "venvs/cctv-ds71/bin/python3"
        assert inst_topology.node_python("jetson-c", tmp_path) == tmp_path / "venvs/deepstream71/bin/python3"
        assert inst_topology.node_template_root("jetson-a", tmp_path) == tmp_path / "product-four-c-01"
        assert inst_topology.node_template_root("jetson-d", tmp_path) == tmp_path / "product-four-d-01"

        session_a = inst_serve.Session("jetson-a", home=tmp_path)
        assert session_a.machine == c_mid
        assert session_a.python == tmp_path / "venvs/cctv-ds71/bin/python3"

        fake_py = inst_topology.node_python("jetson-a", tmp_path)
        fake_py.parent.mkdir(parents=True, exist_ok=True)
        fake_py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        product_main = dest / "product/application/main.py"
        product_main.write_text("print('ok')\n", encoding="utf-8")
        origin = tmp_path / "product-four-c-01/camera_100"
        manifest_out, _, _ = inst_runtime.runtime_configuration(
            origin,
            tmp_path / "runtime-out/a-1",
            {
                "argv": [
                    "/home/sawwave/venvs/deepstream71/bin/python3",
                    "-B",
                    str(origin / "application/main.py"),
                    "--cameras",
                    str(origin / "cameras.json"),
                ]
            },
            {},
            [{"id": "camera_100"}],
            "rtsp://user:pass@192.168.0.10:554/media/1/1/Profile1",
            channel_id="a-1",
            metrics_port=18770,
            product_main=product_main,
            python_executable=fake_py,
        )
        assert manifest_out["argv"][0] == str(fake_py)
        assert manifest_out["argv"][2] == str(product_main)
    finally:
        for mod_name, prev in previous_modules.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev


def test_validation_rejects_invalid_duplicate_and_stale_machine_ids_or_unsafe_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    field_mod = _load_module("field_setup_flex_val", FIELD_SETUP_DIR / "field_setup.py")
    topology_mod = _load_module("topology_flex_val", KIT_DIR / "topology.py")

    # 1) 잘못된 machine_id 형식(대문자/길이 오류) 차단
    bad_mid_env = tmp_path / "bad_mid.env"
    bad_mid_env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8") + "\nJETSON_A_MACHINE_ID=ABCDEF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="32자리 소문자 16진수"):
        field_mod.load_site_config(bad_mid_env)

    # 2) 일부 폴만 덮어썼을 때 기존 폴 기본 machine_id와의 충돌 차단
    collide_env = tmp_path / "collide.env"
    collide_env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8")
        + f"\nJETSON_B_MACHINE_ID={field_mod.DEFAULT_MACHINE_IDS['a']}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="중복된 Jetson machine_id"):
        field_mod.load_site_config(collide_env)

    # 3) 경로 이탈 문자(../, /) 차단
    for key, bad_val in (
        ("JETSON_A_VENV", "../escape"),
        ("JETSON_B_VENV", "sub/venv"),
        ("JETSON_C_TEMPLATE_DIR", "../product-four-a-01"),
    ):
        bad_dir_env = tmp_path / "bad_dir.env"
        bad_dir_env.write_text(
            ENV_EXAMPLE.read_text(encoding="utf-8") + f"\n{key}={bad_val}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="단일 폴더명"):
            field_mod.load_site_config(bad_dir_env)

    nodes_copy = {k: dict(v) for k, v in topology_mod.NODES.items()}
    with pytest.raises(ValueError, match="machine_id"):
        topology_mod.apply_fleet_node_overrides(
            nodes_copy,
            {"jetson-b": {"machine_id": nodes_copy["jetson-a"]["machine_id"]}},
        )

    # 4) site.env의 machine_id를 바꾼 뒤 install-jetson을 다시 안 돌리고 prepare-control을 실행한 경우 차단
    monkeypatch.syspath_prepend(str(FIELD_SETUP_DIR))
    field_cluster = _load_module("field_cluster_flex_val", FIELD_SETUP_DIR / "field_cluster.py")
    current_link = tmp_path / "four-pole-current"
    (current_link / "kit").mkdir(parents=True)
    (current_link / "product/application").mkdir(parents=True)

    valid_env = tmp_path / "valid.env"
    valid_env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8")
        + f"\nJETSON_CURRENT_LINK={current_link}\n"
        + f"JETSON_D_MACHINE_ID={'f' * 32}\n",
        encoding="utf-8",
    )
    cfg = field_mod.load_site_config(valid_env, base_env={"HOME": str(tmp_path)})
    stale_fleet = json.loads((KIT_DIR / "fleet.json").read_text(encoding="utf-8"))
    stale_fleet["camera_layout"] = "four-pole"
    for p in field_mod.POLES:
        stale_fleet["nodes"][f"jetson-{p}"]["last_reported_ip"] = cfg.poles[p].jetson_ip
    (current_link / "kit/fleet.json").write_text(json.dumps(stale_fleet), encoding="utf-8")

    args = SimpleNamespace(command="prepare-control", dry_run=True, output=tmp_path / "out", probes=tmp_path / "probes")
    with pytest.raises(ValueError, match="fleet machine_id와 site.env 불일치"):
        field_cluster.run(cfg, args, lambda *a, **kw: None)
