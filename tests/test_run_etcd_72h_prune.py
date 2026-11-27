"""대용량 청크별 72시간 etcd 선별 보관(export_eligible_chunks)과 prune_owner_history 연계를 검증한다."""

import base64
import json
import uuid

from scripts.ops import prune_owner_history as prune
from scripts.ops import run_etcd_72h_prune as runner
from src.services.edge_shared_owner.partitioned_storage import PartitionedStore
from tests.test_edge_ownership import result
from tests.test_edge_shared_etcd_owner_cas import Gateway
from tests.test_edge_shared_partitioned_storage import active, execute
from tests.test_edge_shared_partitioned_storage import lab as lab
from tests.test_edge_shared_partitioned_storage import no_external as no_external


class _RangeGateway(Gateway):
    """단일 키 조회 외에 prefix range_end 조회를 지원하는 모형 게이트웨이."""

    def request(self, method, path, payload):
        if path.endswith("/range") and "range_end" in payload:
            assert payload.get("serializable") is False
            start = base64.b64decode(payload["key"])
            end = base64.b64decode(payload["range_end"])
            limit = int(payload.get("limit", 256))
            with self.lock:
                rows = [
                    dict(key=k, value=v, mod_revision=str(r))
                    for k, (v, r) in self.data.items()
                    if start <= base64.b64decode(k) < end
                ]
                rows.sort(key=lambda r: base64.b64decode(r["key"]))
                ans = dict(header=self.header(), count=str(len(rows)), kvs=rows[:limit], more=len(rows) > limit)
            return 200, ans
        return super().request(method, path, payload)


def test_export_eligible_chunks_filters_and_roundtrips_with_apply_plan(lab, tmp_path):
    gw = _RangeGateway()
    gw.data.clear()
    store = PartitionedStore(gw, "123", lab.registry, clock=lambda: lab.clock.now)
    assert store.initialize_empty(lab.store.boot_id, lab.store.started_at) == 2

    assignment = active(store, lab)
    # 72시간 이전 사건 2건(ev_stored=미니PC 저장, ev_unconfirmed=미저장) + 관측 2건(obs_old, obs_latest)
    ev_stored = result(lab, assignment, 2, kind="event")
    ack_stored = execute(store, lab, "receive", "jetson-b", ev_stored)["response"]
    ev_unconfirmed = result(lab, assignment, 3, kind="event")
    ack_unconfirmed = execute(store, lab, "receive", "jetson-b", ev_unconfirmed)["response"]
    obs_old = result(lab, assignment, 4, kind="observation")
    ack_obs_old = execute(store, lab, "receive", "jetson-b", obs_old)["response"]
    # progress.accepted 보호용 최신 승인 + progress/latest 보호용 최신 관측
    ev_latest = result(lab, assignment, 5, kind="event")
    ack_ev_latest = execute(store, lab, "receive", "jetson-b", ev_latest)["response"]
    obs_latest = result(lab, assignment, 6, kind="observation")
    execute(store, lab, "receive", "jetson-b", obs_latest)

    # 배정 종료 + 자동 모드 OFF + 73시간 경과
    ctrl, rev = store.read("control")
    ctrl["state"]["assignments"][assignment["assignment_id"]]["state"] = "retired"
    ctrl["state"]["cameras"]["camera_1"]["active_id"] = None
    assert store._commit({"control": rev}, {"control": ctrl}) is not None
    mode = store.automatic_mode(lab.store.boot_id)
    store.automatic_mode(
        lab.store.boot_id,
        dict(request_id=str(uuid.uuid4()), enabled=False, controller_boot_id=lab.store.boot_id, expected_revision=mode["revision"]),
    )
    lab.clock.now += prune.RETENTION_SECONDS + 60
    cutoff = lab.clock.now - prune.RETENTION_SECONDS

    work = tmp_path / "chunks"
    stored_ids = {ack_stored["event_id"], ack_ev_latest["event_id"]}
    summary = runner.export_eligible_chunks(
        gw, "123", work, cutoff=cutoff, minipc_stored_ids=stored_ids, chunk_bundles=1, clock=lambda: lab.clock.now
    )
    # ev_stored + obs_old 2묶음만 선별되어 chunk_bundles=1로 2개 청크가 생성된다.
    assert summary["eligible_bundles"] == 2
    assert len(summary["chunks"]) == 2
    assert summary["skipped"]["minipc_unconfirmed"] == 1
    assert summary["skipped"]["protected"] == 3  # sample_id, ev_latest, obs_latest

    # 각 청크가 표준 prune_owner_history.build_plan / apply_plan과 그대로 맞물려 삭제되는지 검증한다.
    total_deleted = 0
    for ch in summary["chunks"]:
        cdir = work / ch["name"]

        def fake_receipt(batch, folder=cdir):
            manifest = json.loads((folder / batch["batch_id"] / "manifest.json").read_bytes())
            return dict(status="stored", **batch, files=manifest["files"])

        plan = prune.build_plan(cdir, fake_receipt, store, cutoff=cutoff, minipc_stored=lambda eid, row: eid in stored_ids)
        res = prune.apply_plan(
            store, cdir, fake_receipt, plan, compatible_readers=True, minipc_stored=lambda eid, row: eid in stored_ids
        )
        assert res["status"] == "PRUNED"
        total_deleted += res["deleted_keys"]

    assert total_deleted == 6
    assert store.read("results/" + ack_stored["event_id"])[0] is None
    assert store.read("results/" + ack_obs_old["event_id"])[0] is None
    # 미저장 승인 사건과 보호된 최신 사건은 반드시 남아 있어야 한다.
    assert store.read("results/" + ack_unconfirmed["event_id"])[0] is not None
    assert store.read("results/" + ack_ev_latest["event_id"])[0] is not None


def test_wait_compaction_settle_waits_for_lagging_follower(monkeypatch):
    # 팔로워 1대가 아직 압축 중이면 격차가 5% 이내로 수렴해 2틱 안정화될 때까지 기다린다.
    snapshots = iter([
        {"https://a:12379": 4_500, "https://b:12379": 4_100, "https://c:12379": 4_100},  # a 지연(격차 9.7%)
        {"https://a:12379": 4_150, "https://b:12379": 4_100, "https://c:12379": 4_100},  # 수렴 시작(변동)
        {"https://a:12379": 4_150, "https://b:12379": 4_100, "https://c:12379": 4_100},  # 안정 1틱
        {"https://a:12379": 4_150, "https://b:12379": 4_100, "https://c:12379": 4_100},  # 안정 2틱 -> 반환
    ])
    cur_snap = {}
    calls = 0

    class FakePeer:
        def __init__(self, ep, context, token, **kwargs):
            self.ep = ep

        def call_ok(self, path, body):
            nonlocal cur_snap, calls
            if self.ep == "https://a:12379":
                cur_snap = next(snapshots)
                calls += 1
            return {"dbSize": str(cur_snap[self.ep]), "dbSizeInUse": str(cur_snap[self.ep])}

        def close(self):
            pass

    monkeypatch.setattr(runner, "_AdminPeer", FakePeer)
    clock = [0.0]
    settled = runner._wait_compaction_settle(
        ["https://a:12379", "https://b:12379", "https://c:12379"],
        None,
        lambda ep: "tok",
        poll_interval=5.0,
        max_wait=100.0,
        sleep=lambda dt: clock.__setitem__(0, clock[0] + dt),
        monotonic=lambda: clock[0],
    )
    assert calls == 4
    assert settled == {"https://a:12379": 4_150, "https://b:12379": 4_100, "https://c:12379": 4_100}
