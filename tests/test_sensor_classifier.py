from src.services.sensor_classifier import classify_sensor_payload, extract_sensor_data


def test_extract_sensor_data_prefers_data_field():
    payload = {"data": {"temperature": 25.0}, "decoded": {"temperature": 80.0}}

    assert extract_sensor_data(payload) == {"temperature": 25.0}


def test_extract_sensor_data_accepts_unit_suffixed_top_level_fields():
    payload = {
        "temperature_c": 24.3,
        "humidity_pct": 61.5,
        "angle_x_deg": 1.2,
        "angle_y_deg": -0.4,
        "acc_x_g": 0.01,
        "acc_y_g": -0.02,
        "acc_z_g": 0.99,
    }

    extracted = extract_sensor_data(payload)
    assert extracted["temperature_c"] == 24.3
    assert extracted["humidity_pct"] == 61.5
    assert extracted["angle_x_deg"] == 1.2
    assert extracted["angle_y_deg"] == -0.4
    assert extracted["acc_z_g"] == 0.99


def test_classify_sensor_payload_marks_high_temperature_critical():
    risk = classify_sensor_payload({"data": {"temperature": 72.5}})

    assert risk["status"] == "alert"
    assert risk["severity"] == "critical"
    assert risk["event_type"] == "temperature_alert"


def test_classify_sensor_payload_accepts_unit_suffixed_temperature_and_humidity():
    warn_risk = classify_sensor_payload(
        {"data": {"temperature_c": 54.0, "humidity_pct": 78.0}}
    )
    assert warn_risk["status"] == "alert"
    assert warn_risk["severity"] == "warning"
    assert warn_risk["event_type"] == "temperature_alert"

    normal_risk = classify_sensor_payload(
        {"data": {"temperature_c": 0.0, "humidity_pct": 55.0}}
    )
    assert normal_risk["status"] == "normal"
    assert normal_risk["severity"] == "normal"


def test_classify_sensor_payload_marks_tilt_warning():
    risk = classify_sensor_payload({"data": {"angle_x": 31.2}})

    assert risk["status"] == "alert"
    assert risk["severity"] == "warning"
    assert risk["event_type"] == "tilt_alert"


def test_classify_sensor_payload_marks_tilt_critical_with_deg_keys():
    risk = classify_sensor_payload(
        {"data": {"angle_x_deg": 12.0, "angle_y_deg": -46.5}}
    )

    assert risk["status"] == "alert"
    assert risk["severity"] == "critical"
    assert risk["event_type"] == "tilt_alert"


def test_classify_sensor_payload_detects_vibration_warning_and_critical():
    normal = classify_sensor_payload(
        {"data": {"acc_x_g": 0.0, "acc_y_g": 0.0, "acc_z_g": 1.02}}
    )
    assert normal["status"] == "normal"

    warning = classify_sensor_payload(
        {"data": {"acc_x_g": 0.0, "acc_y_g": 0.0, "acc_z_g": 1.55}}
    )
    assert warning["status"] == "alert"
    assert warning["severity"] == "warning"
    assert warning["event_type"] == "vibration_alert"

    critical = classify_sensor_payload(
        {"data": {"acc_x_g": 0.0, "acc_y_g": 0.0, "acc_z_g": 2.15}}
    )
    assert critical["status"] == "alert"
    assert critical["severity"] == "critical"
    assert critical["event_type"] == "vibration_alert"

    # 3축 중 일부가 누락되면 오탐 방지를 위해 진동 경보를 발생시키지 않는다.
    incomplete = classify_sensor_payload({"data": {"acc_x_g": 0.0, "acc_z_g": 2.5}})
    assert incomplete["status"] == "normal"


def test_classify_sensor_payload_prioritizes_critical_over_warning():
    risk = classify_sensor_payload(
        {"data": {"temperature_c": 52.0, "angle_x_deg": 48.0}}
    )

    assert risk["status"] == "alert"
    assert risk["severity"] == "critical"
    assert risk["event_type"] == "tilt_alert"


def test_classify_sensor_payload_uses_composite_tilt_deg_for_diagonal_lean():
    # X·Z 각 성분 경사는 35.3°(warning)지만 +Y 수직축 대비 합성 기울기(tilt_deg)가 45.0°면 critical로 판정한다.
    risk = classify_sensor_payload(
        {"data": {"angle_x_deg": 35.26, "angle_y_deg": 35.26, "tilt_deg": 45.0}}
    )

    assert risk["status"] == "alert"
    assert risk["severity"] == "critical"
    assert risk["event_type"] == "tilt_alert"


def test_classify_sensor_payload_detects_standard_co_and_o2_gas_hazards():
    normal = classify_sensor_payload({"data": {"co_ppm": 1.0, "o2_pct": 20.9}})
    assert normal["status"] == "normal"

    co_warn = classify_sensor_payload({"data": {"co_ppm": 30.0, "o2_pct": 20.9}})
    assert co_warn["status"] == "alert"
    assert co_warn["severity"] == "warning"
    assert co_warn["event_type"] == "co_alert"

    co_crit = classify_sensor_payload({"data": {"co_ppm": 200.0, "o2_pct": 20.9}})
    assert co_crit["status"] == "alert"
    assert co_crit["severity"] == "critical"
    assert co_crit["event_type"] == "co_alert"

    o2_warn = classify_sensor_payload({"data": {"co_ppm": 0.0, "o2_pct": 19.2}})
    assert o2_warn["status"] == "alert"
    assert o2_warn["severity"] == "warning"
    assert o2_warn["event_type"] == "o2_alert"

    o2_low_crit = classify_sensor_payload({"data": {"co_ppm": 0.0, "o2_pct": 17.9}})
    assert o2_low_crit["status"] == "alert"
    assert o2_low_crit["severity"] == "critical"
    assert o2_low_crit["event_type"] == "o2_alert"

    o2_high_crit = classify_sensor_payload({"data": {"co_ppm": 0.0, "o2_pct": 23.5}})
    assert o2_high_crit["status"] == "alert"
    assert o2_high_crit["severity"] == "critical"
    assert o2_high_crit["event_type"] == "o2_alert"


def test_classify_sensor_payload_keeps_explicit_event_type():
    risk = classify_sensor_payload({"type": "vibration_alert", "severity": "warn"})

    assert risk == {
        "status": "alert",
        "severity": "warning",
        "event_type": "vibration_alert",
        "reason": "vibration_alert",
    }


def test_public_api_sensor_fallback_rotates_and_locks_jsonl(monkeypatch, tmp_path):
    import src.api.v1.sensor_readings as sensor_module

    log_file = tmp_path / "sensor_readings.jsonl"
    monkeypatch.setattr(sensor_module, "_SENSOR_LOG", log_file)
    monkeypatch.setattr(sensor_module, "_MAX_SENSOR_LOG_BYTES", 320)
    monkeypatch.setattr(sensor_module, "_MAX_SENSOR_LOG_BACKUPS", 2)

    for idx in range(6):
        sensor_module._append_fallback(
            {
                "device_id": f"fallback-{idx}",
                "table": "t34958",
                "data": {"acc_x_g": 0.0, "acc_y_g": 0.0, "acc_z_g": 2.1 if idx == 5 else 1.0},
            }
        )

    assert log_file.is_file()
    assert (tmp_path / "sensor_readings.jsonl.1").is_file()
    assert not (tmp_path / "sensor_readings.jsonl.3").exists()
    assert (log_file.stat().st_mode & 0o777) == 0o600

    items, total = sensor_module._read_sensor_log(limit=20, offset=0, device_id=None, table=None)
    assert total >= 3
    assert items[0].device_id == "fallback-5"
    assert items[0].status == "alert"
    assert items[0].severity == "critical"
    assert items[0].event_type == "vibration_alert"


