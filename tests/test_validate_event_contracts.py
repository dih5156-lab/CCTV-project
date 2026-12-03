from scripts.validate_event_contracts import _sample_payloads, validate_payload


def test_supported_event_samples_pass_contract_validation():
    results = [validate_payload(payload, index=index) for index, payload in enumerate(_sample_payloads())]

    assert all(result["valid"] for result in results)
    assert {result["event_type"] for result in results} >= {
        "person",
        "helmet",
        "fall_detected",
        "face_recognized",
        "danger_zone",
        "appearance_match",
        "tilt_alert",
    }


def test_invalid_confidence_is_error():
    result = validate_payload(
        {"camera_id": "cam-1", "type": "person", "confidence": 1.2, "timestamp": 1.0}
    )

    assert result["valid"] is False
    assert "confidence must be between 0 and 1" in result["errors"]


def test_optional_detail_missing_is_warning_not_error():
    result = validate_payload(
        {"camera_id": "cam-1", "type": "fall_detected", "confidence": 0.8, "timestamp": 1.0}
    )

    assert result["valid"] is True
    assert any("fall_direction" in warning for warning in result["warnings"])


def test_canonical_fields_and_legacy_fields_are_both_present():
    result = validate_payload(
        {"camera_id": "cam-1", "type": "helmet", "confidence": 0.9, "timestamp": 1.0}
    )

    canonical = result["canonical"]
    assert canonical["type"] == "helmet"
    assert canonical["camera_id"] == "cam-1"
    assert canonical["event"]["event_type"] == "helmet"
    assert canonical["schema_version"] == "1.0"


def test_sensor_sample_preserves_sensor_message_and_source_type():
    # 센서 샘플이 실제 센서 생성 경로의 message_type/source_type을 보존하는지 확인한다.
    results = [validate_payload(payload, index=index) for index, payload in enumerate(_sample_payloads())]
    tilt = next(item for item in results if item["event_type"] == "tilt_alert")

    assert tilt["valid"] is True
    assert tilt["canonical"]["message_type"] == "sensor_event"
    assert tilt["canonical"]["event"]["source_type"] == "sensor"


def test_misclassified_sensor_event_fails_contract_validation():
    # 센서 이벤트가 영상 기본값으로 오분류되면 계약 검증이 실패해야 한다.
    result = validate_payload(
        {
            "device_id": "sensor-01",
            "type": "tilt_alert",
            "timestamp": 1770000000.0,
            "metadata": {"telemetry": {"angle_x_deg": 52.0}},
        }
    )

    assert result["valid"] is False
    assert "sensor event must have message_type='sensor_event'" in result["errors"]
    assert "sensor event must have event.source_type='sensor'" in result["errors"]
