"""
service/sensor_service.py
=========================
Go 원본: aiot-tlv-parser/pkg/service/sensor_service.go

MQTT로 수신된 센서 페이로드를 처리하는 핵심 서비스입니다.
Base64 디코딩 → TLV 파싱 → 테이블별 데이터 구조 생성 → DB 큐 추가 → 이벤트 처리

Go의 타입 어설션(type assertion) → Python의 isinstance() + dict.get() 로 변환됩니다.
"""

import base64
import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import List

from database.connection import DB
from database.models import (
    T3,
    T34950,
    T34952,
    T34954,
    T34955,
    T34956,
    T34957,
    T34958,
    DefaultSensorData,
    Notification,
    SensorData,
)
from database.processor import DataProcessor
from mqtt.interfaces import SensorDataProcessor
from tlv.parser import Parser

from service.device_info_service import DeviceInfoService
from service.event_service import EventService
from time_utils import now_kst, timestamp_ms_to_kst

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 메시지 데이터 구조
# Go 원본의 MessageData 구조체에 해당한다.
# ──────────────────────────────────────────────

@dataclass
class GatewayInfo:
    """
    Go: type GatewayInfo struct { GwEUI, ChannelPlan string; Latitude, Longitude float64; Altitude int }
    """
    gw_eui: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: int = 0
    channel_plan: str = ""


@dataclass
class RxMetadata:
    """
    Go: type RxMetadata struct { Channel, Frequency, RSSI int; SNR float64; Time, Timestamp int64; ... }
    """
    gateway_info: GatewayInfo = field(default_factory=GatewayInfo)
    modulation: str = ""
    data_rate: str = ""
    coding_rate: str = ""
    timestamp: int = 0
    time: int = 0
    gps_time: int = 0
    channel: int = 0
    frequency: int = 0
    rssi: int = 0
    snr: float = 0.0
    gw_recv_time: str = ""


@dataclass
class MessageData:
    """
    MQTT JSON 메시지 전체 구조
    Go: type MessageData struct { MessageID, AppEUI, DevEUI, Payload string; RxMetadata []RxMetadata; ... }
    """
    message_id: str = ""
    app_eui: str = ""
    dev_eui: str = ""
    payload: str = ""
    is_confirmed: bool = False
    f_port: int = 0
    f_cnt_up: int = 0
    rx_metadata: List[RxMetadata] = field(default_factory=list)


# ──────────────────────────────────────────────
# 센서 서비스
# Go 원본의 SensorService 구조체에 해당한다.
# ──────────────────────────────────────────────

class SensorService(SensorDataProcessor):
    """
    센서 데이터 처리 서비스 (MQTT SensorDataProcessor 구현체)
    Go: type SensorService struct { ... }
    """

    def __init__(self, db: DB, edgex_forwarder=None, ingest_store=None):
        """
        Go: func NewSensorService(db *database.DB) *SensorService

        Args:
            edgex_forwarder: EdgeXForwarder 인스턴스 (없으면 EdgeX 발행 비활성화)
        """
        from datetime import timedelta
        self._db = db
        self._ingest_store = ingest_store
        self._receipt_lock = threading.RLock()
        self._data_processor = (
            DataProcessor(db, interval=timedelta(seconds=1)) if ingest_store is None else None
        )
        self._tlv_parser = Parser()
        self.device_info = DeviceInfoService()
        self.event_service = EventService(db)
        self._edgex_forwarder = edgex_forwarder
        self._projection_worker = None
        self._record_worker = None
        if ingest_store is not None:
            from database.sensor_projection_worker import SensorProjectionWorker

            from src.sensor_record import SensorRecordStore, SensorRecordWorker
            self._record_worker = SensorRecordWorker(SensorRecordStore(ingest_store.path))
            self._projection_worker = SensorProjectionWorker(ingest_store, db, self._recover_receipt)
            self._projection_worker.start()
            self._record_worker.start()

    def process_sensor_data(
        self,
        app_id: str,
        dev_eui: str,
        payload: str,
        channel: int,
        frequency: int,
        received_at: int,
        uplink_metadata: dict | None = None,
    ) -> None:
        raw = dict(app_id=app_id, dev_eui=dev_eui, payload=payload, channel=channel,
                   frequency=frequency, received_at=received_at, uplink_metadata=uplink_metadata)
        store = getattr(self, "_ingest_store", None)
        if store is None:
            self._process_sensor_data(**raw)
            return
        ingest_id = store.accept("tlv_mqtt", dev_eui, raw)
        receipt = store.get(ingest_id)
        if receipt["stage"] == "quarantined":
            return
        try:
            self._process_sensor_data(**receipt["raw"], ingest_id=ingest_id)
        except Exception as error:
            store.retry(ingest_id, type(error).__name__)
            raise

    def process_mqtt_message(self, topic: str, payload: bytes) -> None:
        """Commit original bytes before decoding; propagate failures before T1."""
        with self._receipt_lock:
            ingest_id = self._ingest_store.accept_mqtt("tlv_mqtt", topic, payload)
            try:
                self._prepare_mqtt_receipt(self._ingest_store.get(ingest_id), emit_outputs=True)
            except Exception as error:
                # T1 already owns this input. The worker retries this same receipt.
                logger.warning("TLV receipt retained for recovery: %s (%s)", ingest_id, type(error).__name__)
                try:
                    self._ingest_store.retry(ingest_id, type(error).__name__)
                except Exception:
                    logger.exception("Could not record TLV retry state: %s", ingest_id)

    def _prepare_mqtt_receipt(self, receipt: dict, *, emit_outputs: bool) -> None:
        from mqtt.uplink import UplinkDecoder
        try:
            raw = receipt["raw"]
            arguments = UplinkDecoder().decode(raw["topic"], base64.b64decode(raw["payload_base64"], validate=True))
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            self._ingest_store.quarantine(receipt["ingest_id"], "invalid_mqtt_envelope")
            return
        self._process_sensor_data(**arguments, ingest_id=receipt["ingest_id"], emit_outputs=emit_outputs)

    def _recover_receipt(self, receipt: dict) -> None:
        if receipt["raw_format"] == "mqtt_bytes_base64":
            with self._receipt_lock:
                receipt = self._ingest_store.get(receipt["ingest_id"])
                if receipt["stage"] == "pending":
                    self._prepare_mqtt_receipt(receipt, emit_outputs=False)
            return
        self._process_sensor_data(**receipt["raw"], ingest_id=receipt["ingest_id"], emit_outputs=False)

    def _process_sensor_data(
        self,
        app_id: str,
        dev_eui: str,
        payload: str,
        channel: int,
        frequency: int,
        received_at: int,
        uplink_metadata: dict | None = None,
        *,
        ingest_id: str | None = None,
        emit_outputs: bool = True,
    ) -> None:
        """
        MQTT 수신 데이터 처리 메인 로직
        Go: func (s *SensorService) ProcessSensorData(appID, devEUI, message string, ...) error

        처리 흐름:
          1. Base64 디코딩
          2. DeviceID 조회
          3. TLV 파싱 (오프셋 8)
          4. 테이블별 데이터 구조 생성 및 큐 추가
          5. SensorData (통합 원시 레코드) 큐 추가
          6. 이벤트 여부 확인 → 알림 큐 추가
        """
        # 1. Base64 디코딩
        # Go 원본의 base64.StdEncoding.DecodeString(message)에 해당한다.
        try:
            decoded_payload = base64.b64decode(payload, validate=True)
        except Exception as e:
            logger.error(f"Failed to decode base64 payload for devEUI {dev_eui}: {e}")
            if ingest_id is not None:
                self._ingest_store.quarantine(ingest_id, "invalid_base64")
            return

        # 2. 장치 ID 조회
        device_id = self.device_info.get_device_id(dev_eui)
        if not device_id:
            allow_unknown = os.environ.get("AIOT_ALLOW_UNKNOWN_DEVICES", "true").strip().lower()
            if allow_unknown in {"1", "true", "yes", "on"}:
                device_id = dev_eui
                logger.warning(
                    "Device ID not found for devEUI %s; using devEUI as fallback device_id",
                    dev_eui,
                )
            else:
                logger.error(f"Device ID not found for devEUI: {dev_eui}")
                raise ValueError(f"device ID not found for devEUI: {dev_eui}")

        # 3. TLV 파싱 (Go 원본의 s.tlvParser.DecodeLwM2MTLV(decodedPayload, 8))
        try:
            parsed_tlv = self._tlv_parser.decode_lwm2m_tlv(decoded_payload, 8)
        except Exception as e:
            logger.error(f"Failed to parse TLV for devEUI {dev_eui}: {e}")
            if ingest_id is not None:
                self._ingest_store.quarantine(ingest_id, "invalid_tlv")
            return

        if not parsed_tlv:
            logger.error(f"No TLV data parsed for devEUI: {dev_eui}")
            if ingest_id is not None:
                self._ingest_store.quarantine(ingest_id, "empty_tlv")
                return
            raise ValueError(f"no TLV data parsed for devEUI: {dev_eui}")

        payload_hex = decoded_payload.hex()
        received_dt = _unix_milli_to_kst(received_at)
        created_dt = _get_created_at(parsed_tlv.data)

        # 파싱 성공 로그
        data_fields = {k: v for k, v in parsed_tlv.data.items() if k != "tableName"}
        logger.info(f"[{parsed_tlv.table_name}] devEUI={dev_eui} deviceID={device_id} data={data_fields}")

        # 공통 센서 데이터 (Go: DefaultSensorData)
        base = DefaultSensorData(
            app_eui=app_id,
            dev_eui=dev_eui,
            device_id=device_id,
            created_at=created_dt,
            payload=payload_hex,
            channel=channel,
            frequency=frequency,
            received_at=received_dt,
        )

        # 4. 테이블별 데이터 구조 생성 및 큐 추가
        # Go 원본의 parsedTLV.TableName switch 분기에 해당한다.
        table = parsed_tlv.table_name
        d = parsed_tlv.data
        records = []

        if table == "t3":
            records.append(T3(
                app_eui=app_id, dev_eui=dev_eui, device_id=device_id,
                payload=payload_hex, channel=channel, frequency=frequency,
                received_at=received_dt,
                manufacturer=_get_str(d, "manufacturer"),
                model_number=_get_str(d, "model_number"),
                firmware_version=_get_str(d, "firmware_version"),
                reboot=_get_bool(d, "reboot"),
                factory_reset=_get_bool(d, "factory_reset"),
                battery_level=_get_int(d, "battery_level_pct"),
                error_code=_get_int(d, "error_code"),
                reset_error_code=_get_int(d, "reset_error_code"),
                supported_binding_and_modes=_get_str(d, "supported_binding_and_modes"),
                hardware_version=_get_str(d, "hardware_version"),
                battery_status=_get_int(d, "battery_status"),
            ))
        elif table == "t34950":
            records.append(T34950(
                sensor_data=base,
                water_level=_get_float(d, "water_level_m"),
                flow_velocity=_get_float(d, "flow_velocity_mps"),
                rain_fall=_get_float(d, "rain_fall_mm"),
                reporting_period=_get_int(d, "reporting_period_s"),
            ))
        elif table == "t34952":
            records.append(T34952(
                sensor_data=base,
                flood_level=_get_float(d, "flood_level_m"),
                reporting_period=_get_int(d, "reporting_period_s"),
            ))
        elif table == "t34954":
            records.append(T34954(
                sensor_data=base,
                temperature=_get_float(d, "temperature_c"),
                humidity=_get_float(d, "humidity_pct"),
                reporting_period=_get_int(d, "reporting_period_s"),
            ))
        elif table == "t34955":
            records.append(T34955(
                sensor_data=base,
                angle_x=_get_float(d, "angle_x_deg"),
                angle_y=_get_float(d, "angle_y_deg"),
                reporting_angle_threshold=_get_float(d, "reporting_angle_threshold_deg"),
                relative_angle_value_reset=_get_float(d, "relative_angle_value_reset"),
                reporting_period=_get_int(d, "reporting_period_s"),
            ))
        elif table == "t34956":
            records.append(T34956(
                sensor_data=base,
                fire_alarm=_get_bool(d, "fire_alarm"),
                reporting_period=_get_int(d, "reporting_period_s"),
            ))
        elif table == "t34957":
            records.append(T34957(
                sensor_data=base,
                temperature=_get_float(d, "temperature_c"),
                angle_x=_get_float(d, "angle_x_deg"),
                angle_y=_get_float(d, "angle_y_deg"),
                event_code=_get_bool(d, "event_code"),
            ))
        elif table == "t34958":
            records.append(T34958(
                sensor_data=base,
                acc_x=_get_float(d, "acc_x_g"),
                acc_y=_get_float(d, "acc_y_g"),
                acc_z=_get_float(d, "acc_z_g"),
                gyro_x=_get_float(d, "gyro_x_dps"),
                gyro_y=_get_float(d, "gyro_y_dps"),
                gyro_z=_get_float(d, "gyro_z_dps"),
                angle_x=_get_float(d, "angle_x_deg"),
                angle_y=_get_float(d, "angle_y_deg"),
                event_code=_get_bool(d, "event_code"),
            ))
        elif table == "t34959":
            # 임시 Object ID 34959(가스+6축 MEMS 고정 40바이트)는 통합 sensor_data JSONB와 EdgeX로 전달한다.
            pass
        else:
            logger.warning(f"Unknown table name: {table}")
            if ingest_id is not None:
                self._ingest_store.quarantine(ingest_id, "unsupported_tlv")
                return

        # 5. 통합 원시 센서 데이터 레코드 큐 추가
        # Go 원본의 database.SensorData 생성에 해당한다.
        sensor_data = SensorData(
            sensor_data=DefaultSensorData(
                app_eui=app_id,
                dev_eui=dev_eui,
                device_id=device_id,
                created_at=created_dt,
                received_at=received_dt,
                payload=payload_hex,
                channel=channel,
                frequency=frequency,
            ),
            object_id=table.lstrip("t"),  # "t34950" → "34950"
            payload_tlv=d,
            is_event=_get_bool(d, "event_code"),
        )
        records.append(sensor_data)
        if ingest_id is None:
            for record in records:
                self._data_processor.add_data(record)
        else:
            from database.sensor_projection import encode_records
            try:
                projection = encode_records(records)
            except (TypeError, ValueError):
                self._ingest_store.quarantine(ingest_id, "invalid_projection")
                return
            self._ingest_store.prepare(ingest_id, projection)

        if not emit_outputs:
            return

        # 5-b. EdgeX MQTT 발행 (EDGEX_MQTT_HOST 설정 시)
        if self._edgex_forwarder is not None:
            self._edgex_forwarder.publish(
                dev_eui=dev_eui,
                app_eui=app_id,
                device_id=device_id,
                table_name=table,
                data=d,
                received_at=received_at,
                uplink_metadata=uplink_metadata,
            )

        # 6. 이벤트 처리 (Go 원본의 isEvent(parsedTLV.Data) 조건에 해당한다.)
        if _is_event(d):
            user_ids, found = self.event_service.get_user_ids_by_app_eui(app_id)
            if found and user_ids:
                for user_id in user_ids:
                    self.event_service.add_notification_to_queue(Notification(
                        user_id=user_id,
                        app_eui=app_id,
                        dev_eui=dev_eui,
                        device_id=device_id,
                        object_id=table.lstrip("t"),
                    ))
            else:
                logger.warning(f"No user IDs found for appID: {app_id}")

    def close(self) -> None:
        """
        서비스 리소스 정리
        Go: func (s *SensorService) Close()
        """
        if getattr(self, "_record_worker", None) is not None:
            self._record_worker.close()
        if self._projection_worker is not None:
            self._projection_worker.close()
        if self._data_processor is not None:
            self._data_processor.close()
        self.event_service.close()


# ──────────────────────────────────────────────
# 헬퍼 함수들 (TLV 딕셔너리에서 타입별 값 추출)
# Go 원본의 getFloat64FromTLV, getStringFromTLV, getIntFromTLV, getBoolFromTLV에 해당한다.
# ──────────────────────────────────────────────

def _get_float(data: dict, key: str) -> float:
    """
    Go: func getFloat64FromTLV(data map[string]interface{}, key string) float64
    """
    val = data.get(key)
    if isinstance(val, float):
        return val
    if isinstance(val, (int, bool)):
        return float(val)
    return 0.0


def _get_str(data: dict, key: str) -> str:
    """
    Go: func getStringFromTLV(data map[string]interface{}, key string) string
    """
    val = data.get(key)
    if isinstance(val, str):
        return val
    return ""


def _get_int(data: dict, key: str) -> int:
    """
    Go: func getIntFromTLV(data map[string]interface{}, key string) int
    """
    val = data.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, float):
        return int(val)
    return 0


def _get_bool(data: dict, key: str) -> bool:
    """
    Go: func getBoolFromTLV(data map[string]interface{}, key string) bool
    """
    val = data.get(key)
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val == 1
    if isinstance(val, float):
        return val == 1.0
    return False


def _get_created_at(data: dict) -> datetime:
    """
    TLV 데이터에서 created_at 타임스탬프 추출
    Go: func getCreatedAt(data map[string]interface{}) time.Time
    """
    created_at = data.get("created_at")
    if isinstance(created_at, int):
        # Go 원본의 time.UnixMilli(timestamp).UTC()에 해당한다.
        return _unix_milli_to_kst(created_at)
    return now_kst()


def _unix_milli_to_kst(ms: int) -> datetime:
    """Unix 밀리초를 KST datetime으로 변환한다."""
    return timestamp_ms_to_kst(ms)


def _is_event(data: dict) -> bool:
    """
    이벤트 여부 확인
    Go: func isEvent(data map[string]interface{}) bool
    """
    event_code = data.get("event_code")
    if isinstance(event_code, bool):
        return event_code
    if isinstance(event_code, int):
        return event_code == 1
    return False
