"""4폴 현장 Jetson 패키지 설치기.

기존 제품 사본을 새 폴더로 복사해 판단기·실행기·결과 원장을 함께 교체하고, 상주 데몬 기동 경로(`auto_pole.py --daemon`)에서
4폴 정책을 실제 판단기로 읽는지 점검한다. 운영 중인 제품 사본·서비스·인증·상태 폴더는 변경하지 않는다.
"""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE = "application/src/services/edge_auto_handoff.py"
OVERLAYS = (
    JUDGE,
    "application/runners/run_edge_orchestration.py",
    "application/src/services/edge_ownership.py",
    "application/src/services/edge_result_context.py",
    "application/src/services/edge_service.py",
    "application/src/services/edge_handoff.py",
    "application/src/services/edge_orchestrator.py",
    "application/src/services/edge_result_dds.py",
    "application/src/services/edge_result_delivery.py",
    "application/src/config/config.py",
    "application/src/core/_deepstream_source_manager.py",
    "application/src/core/_deepstream_event_factory.py",
    "application/src/core/_deepstream_event_queue.py",
    "application/src/core/event_dispatcher.py",
    "application/src/core/video_event_ingest.py",
    "application/src/bootstrap/runtime.py",
    "application/src/event_ingest_store.py",
    "application/src/core/deepstream_processor.py",
    "application/src/services/edge_shared_owner/partitioned_storage.py",
    "application/src/services/edge_shared_owner/owner_http_store.py",
    "application/scripts/ops/sync_minipc_storage.py",
)
# A/B 제품 사본에는 integration/partitioned_storage.py도 공존하므로 목록에 있을 때 함께 교체한다.
OPTIONAL_OVERLAYS = (
    "integration/partitioned_storage.py",
)
NODES = ("jetson-a", "jetson-b", "jetson-c", "jetson-d")
_MACHINE_ID_RE = re.compile(r"[0-9a-f]{32}")
_SAFE_DIR_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def verify_runtime_python(application, manifest):
    """모델·가상환경을 제외한 설치 제품의 파이썬 파일 목록과 내용을 출고본과 대조한다."""
    excluded = {"test", "tests", "venv", "env", "site-packages", "dist-packages", "__pycache__", "models",
                "model", "datasets", "dataset", "data", "output", "outputdata", "outputs", "archive", "archives",
                "build", "dist", "credentials", "auth", "secrets", "logs", "node_modules", "third_party"}
    expected = {name: digest for digest, name in (row.split("  ", 1) for row in manifest.read_text().splitlines())}
    actual = {}

    def walk_error(error):
        raise error

    for parent, dirs, files in os.walk(application, onerror=walk_error):
        folder = Path(parent)
        dirs[:] = [name for name in dirs if name.lower() not in excluded and not name.startswith(".")
                   and not (folder / name / "pyvenv.cfg").is_file()]
        sources = [name for name in files if name.endswith(".py")]
        for name in dirs + sources:
            if (folder / name).is_symlink():
                raise ValueError(f"공통 실행 소스에 심볼릭 링크가 있습니다: {folder / name}")
        for name in sources:
            path = folder / name
            actual[path.relative_to(application).as_posix()] = sha256(path)
    if actual != expected:
        bad = sorted(name for name in actual.keys() | expected.keys() if actual.get(name) != expected.get(name))
        raise ValueError(f"공통 실행 소스 불일치 {len(bad)}건: {bad[:5]}")
    return len(actual)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sums(root, sums="SHA256SUMS"):
    """목록의 모든 파일 해시를 대조한다. 경로 이탈 항목은 거부한다."""
    root = Path(root)
    names = []
    for line in (root / sums).read_text().splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"잘못된 무결성 목록: {name}")
        if sha256(root / relative) != digest:
            raise ValueError(f"SHA 불일치: {root / relative}")
        names.append(name)
    return names


def reseal(root, names):
    """복사·교체가 끝난 파일 목록의 해시를 다시 쓴다. 목록에 없는 파일은 추가하지 않는다."""
    (Path(root) / "SHA256SUMS").write_text("".join(f"{sha256(Path(root) / n)}  {n}\n" for n in names))


def write_private(path, text):
    path.write_text(text)
    path.chmod(0o600)


def _merge_node_overrides(layout_dict, layout_key, cli_map, validator, label):
    """fleet-layout.json과 CLI 인자의 노드별 선택 오버라이드를 병합하고 키·형식을 검증한다."""
    merged = dict(layout_dict.pop(layout_key, None) or {})
    if cli_map:
        merged.update(cli_map)
    if merged:
        unknown = sorted(set(merged) - set(NODES))
        if unknown:
            raise ValueError(f"알 수 없는 {layout_key} 키: {unknown}")
        for target_node, raw_val in merged.items():
            merged[target_node] = validator(target_node, raw_val, label)
    return merged


def _validate_machine_id(target_node, raw_val, label):
    text = str(raw_val).strip()
    if not _MACHINE_ID_RE.fullmatch(text):
        raise ValueError(f"{target_node}: {label}는 32자리 소문자 16진수여야 합니다: {raw_val!r}")
    return text


def _validate_safe_dir_name(target_node, raw_val, label):
    text = str(raw_val).strip()
    if not _SAFE_DIR_NAME_RE.fullmatch(text):
        raise ValueError(f"{target_node}: {label}는 경로 구분자가 없는 단일 폴더명이어야 합니다: {raw_val!r}")
    return text


def install(
    node,
    source,
    dest,
    fleet_layout=None,
    node_ips=None,
    *,
    node_machine_ids=None,
    node_venvs=None,
    node_template_dirs=None,
    control_plane_only=False,
):
    verify_sums(HERE, "PACKAGE_SHA256SUMS")
    dest = Path(dest).expanduser().absolute()
    partial = dest.with_name(dest.name + ".partial")
    if dest.exists() or partial.exists():
        raise ValueError(f"기존 설치 폴더를 덮지 않음: {dest}")
    source = Path(source).expanduser().resolve(strict=True)
    # 원본 제품 사본이 이미 손상됐다면 교체 후 재봉인으로 숨기지 않도록 복사 전에 확인한다.
    product_names = verify_sums(source)
    missing = [rel for rel in OVERLAYS if rel not in product_names]
    if missing:
        raise ValueError(f"원본 제품 무결성 목록에 오버레이 대상이 없습니다: {missing}")
    layout = json.loads(Path(fleet_layout).read_text()) if fleet_layout else {}
    allowed_layout_keys = {
        "camera_layout",
        "pole_cameras",
        "node_ips",
        "node_machine_ids",
        "node_venvs",
        "node_template_dirs",
    }
    if set(layout) - allowed_layout_keys or layout.get("camera_layout", "four-pole") != "four-pole":
        raise ValueError("fleet-layout은 configure_site.py가 만든 4폴 배치 항목이어야 합니다")
    override_ips = dict(layout.pop("node_ips", None) or {})
    if node_ips:
        override_ips.update(node_ips)
    if override_ips:
        if set(override_ips) - set(NODES):
            raise ValueError(f"알 수 없는 node_ips 키: {sorted(set(override_ips) - set(NODES))}")
        seen_ips = set()
        for ip_text in override_ips.values():
            addr = ipaddress.IPv4Address(str(ip_text))
            if not addr.is_private or addr.is_loopback or addr.is_unspecified or addr.is_link_local:
                raise ValueError(f"사설 IPv4가 아닌 노드 주소: {ip_text}")
            if str(addr) in seen_ips:
                raise ValueError(f"중복된 노드 IP: {ip_text}")
            seen_ips.add(str(addr))
    override_machine_ids = _merge_node_overrides(
        layout, "node_machine_ids", node_machine_ids, _validate_machine_id, "machine_id"
    )
    override_venvs = _merge_node_overrides(
        layout, "node_venvs", node_venvs, _validate_safe_dir_name, "venv"
    )
    override_template_dirs = _merge_node_overrides(
        layout, "node_template_dirs", node_template_dirs, _validate_safe_dir_name, "template_dir"
    )
    if override_machine_ids and len(set(override_machine_ids.values())) != len(override_machine_ids):
        raise ValueError("설치 대상 4폴 사이에 중복된 machine_id가 있습니다")
    # 일부 폴만 예비 보드로 교체할 때도 기존 폴의 기본 machine_id와 충돌하지 않는지 설치 전에 검증한다.
    base_fleet_path = HERE / "kit" / "fleet.json"
    if override_machine_ids and base_fleet_path.is_file():
        base_fleet = json.loads(base_fleet_path.read_text())
        effective_mids = {
            n: override_machine_ids.get(n, base_fleet["nodes"][n]["machine_id"])
            for n in NODES
        }
        if len(set(effective_mids.values())) != len(NODES):
            raise ValueError("설치 대상 4폴 사이에 중복된 machine_id가 있습니다")

    partial.mkdir(mode=0o700, parents=True)
    product = partial / "product"
    # 원본 무결성 목록에 캐시 파일이 포함된 사본도 있으므로 목록 그대로 복사하고 바이트코드만 제외한다.
    shutil.copytree(source, product, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    applied_overlays = list(OVERLAYS) + [rel for rel in OPTIONAL_OVERLAYS if rel in product_names]
    cfg_rel = "application/config/control_plane_only.json"
    # 복사한 심볼릭 링크가 가리키는 기존 운영 제품에는 쓰지 않는다.
    write_targets = [*applied_overlays, "SHA256SUMS"]
    if control_plane_only:
        write_targets.append(cfg_rel)
    try:
        for rel in write_targets:
            (product / rel).resolve().relative_to(product.resolve())
    except (ValueError, RuntimeError, OSError) as error:
        shutil.rmtree(partial)
        raise ValueError(f"설치 폴더를 벗어나거나 해석할 수 없는 쓰기 경로: {rel}") from error
    for rel in applied_overlays:
        shutil.copy2(HERE / "overlay" / rel, product / rel)
    runtime_manifest = partial / "RUNTIME_PY_SHA256SUMS"
    shutil.copyfile(HERE / runtime_manifest.name, runtime_manifest)
    try:
        runtime_count = verify_runtime_python(product / "application", runtime_manifest)
    except (ValueError, OSError):
        shutil.rmtree(partial)
        raise
    # 제어 평면 전용 etcd + 미니PC 직송 저장 모드를 켤 때는 설정 파일을 생성하고 무결성 목록에도 함께 봉인한다.
    if control_plane_only:
        cfg_path = product / cfg_rel
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(
            json.dumps(
                {"enabled": True, "progress_min_interval": 3.0, "direct_outbox": True},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        if cfg_rel not in product_names:
            product_names.append(cfg_rel)
    reseal(product, product_names)
    kit = partial / "kit"
    shutil.copytree(HERE / "kit", kit)
    kit_names = verify_sums(kit)
    if (HERE / "ops-tools").is_dir():
        shutil.copytree(HERE / "ops-tools", partial / "ops-tools")
    version_meta = None
    if (HERE / "VERSION.json").is_file():
        shutil.copy2(HERE / "VERSION.json", partial / "VERSION.json")
        version_meta = json.loads((HERE / "VERSION.json").read_text(encoding="utf-8"))
    fleet = json.loads((kit / "fleet.json").read_text())
    fleet.update(layout, camera_layout="four-pole", product_root=str(dest / "product"))
    for target_node, ip_text in override_ips.items():
        fleet["nodes"][target_node]["last_reported_ip"] = str(ipaddress.IPv4Address(str(ip_text)))
    for target_node, mid in override_machine_ids.items():
        fleet["nodes"][target_node]["machine_id"] = mid
    if len({fleet["nodes"][n]["machine_id"] for n in NODES}) != len(NODES):
        shutil.rmtree(partial)
        raise ValueError("설치 대상 4폴 사이에 중복된 machine_id가 있습니다")
    for target_node, venv_name in override_venvs.items():
        fleet["nodes"][target_node]["venv"] = venv_name
    for target_node, tdir in override_template_dirs.items():
        fleet["nodes"][target_node]["template_dir"] = tdir
    (kit / "fleet.json").write_text(json.dumps(fleet, ensure_ascii=False, indent=2) + "\n")
    reseal(kit, kit_names)
    os.replace(partial, dest)

    # 정책은 설치된 묶음의 배치에서 만든다. 6 FPS 하한은 현재 운영 정책과 같은 값이다.
    sys.path.insert(0, str(dest / "kit"))
    import auto_pole

    policy = dict(auto_pole.default_daemon_policy(), minimum_inference_fps=6.0)
    policy_path = dest / "four-pole-6fps-policy.json"
    write_private(policy_path, json.dumps(policy, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    # systemd에는 설치하지 않는 예시 drop-in이다. 적용은 운영 승인 후 사람이 수행한다.
    write_private(dest / "cctv-edge-auto-four-pole.conf.example", (
        "[Service]\n"
        f"WorkingDirectory={dest / 'kit'}\n"
        "ExecStart=\n"
        f"ExecStart=/usr/bin/python3 -B {dest / 'kit' / 'auto_pole.py'} --node %i --daemon "
        f"--policy-file {policy_path}\n"))
    check = subprocess.run(
        [sys.executable, "-B", str(dest / "kit" / "auto_pole.py"), "--node", node, "--daemon",
         "--check-policy", "--policy-file", str(policy_path)],
        cwd=dest / "kit", capture_output=True, text=True, timeout=120)
    overlay_hashes = {rel: sha256(dest / "product" / rel) for rel in applied_overlays}
    result = {
        "node": node,
        "version": version_meta,
        "source_product": str(source),
        "judge_sha256": overlay_hashes[JUDGE],
        "overlays_sha256": overlay_hashes,
        "runtime_python_files": runtime_count,
        "runtime_python_manifest_sha256": sha256(dest / runtime_manifest.name),
        "check_returncode": check.returncode,
        "check": json.loads(check.stdout.strip().splitlines()[-1]) if check.returncode == 0 else None,
        "check_stderr_tail": check.stderr[-2000:],
    }
    write_private(dest / "install-check.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def parse_node_map(raw):
    """node=value,... 형식의 노드별 설정 문자열을 딕셔너리로 파싱한다."""
    if not raw:
        return None
    result = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"node=value 형식 필요: {item}")
        key, val = item.split("=", 1)
        result[key.strip()] = val.strip()
    return result


def parse_node_ips(raw):
    """--node-ips jetson-a=192.168.0.11,... 형식을 딕셔너리로 파싱한다."""
    return parse_node_map(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", choices=NODES, required=True)
    parser.add_argument("--dest", required=True, help="새 설치 폴더(존재하면 중단)")
    parser.add_argument("--source-product", default="~/product-owner-current", help="복사할 기존 제품 사본")
    parser.add_argument("--fleet-layout", help="configure_site.py가 만든 fleet-layout.json(생략 시 a-1~d-4)")
    parser.add_argument("--node-ips", help="현장 대역 전환 시 4노드 IP 지정 (예: jetson-a=192.168.0.11,jetson-b=192.168.0.12,...)")
    parser.add_argument("--node-machine-ids", help="예비 보드 교체·스왑 시 노드별 32자리 /etc/machine-id 지정")
    parser.add_argument("--node-venvs", help="보드 교체 시 노드별 ~/venvs/<이름> 지정 (예: jetson-a=cctv-ds71)")
    parser.add_argument("--node-template-dirs", help="보드 스왑 시 노드별 ~/product-four-*-01 템플릿 폴더명 지정")
    parser.add_argument("--control-plane-only", action="store_true", help="제어 평면 전용 etcd + 미니PC 직송 저장 설정(control_plane_only.json) 생성")
    args = parser.parse_args()
    os.umask(0o077)
    result = install(
        args.node,
        args.source_product,
        args.dest,
        args.fleet_layout,
        parse_node_ips(args.node_ips),
        node_machine_ids=parse_node_map(args.node_machine_ids),
        node_venvs=parse_node_map(args.node_venvs),
        node_template_dirs=parse_node_map(args.node_template_dirs),
        control_plane_only=args.control_plane_only,
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    raise SystemExit(0 if result["check_returncode"] == 0 and result["check"]["status"] == "POLICY_OK" else 1)


if __name__ == "__main__":
    main()
