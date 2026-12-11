"""
tlv/parser.py
=============
Go 원본: aiot-tlv-parser/pkg/tlv/parser.go

LwM2M TLV(Type-Length-Value) 바이너리 프로토콜 파서 모듈입니다.
Go의 encoding/binary + math → Python의 struct 모듈로 변환되었습니다.

TLV 구조 개요:
  [TypeByte(1) | ID(1 or 2) | Value(N bytes)]
  TypeByte 값에 따라 Value의 길이와 해석 방법이 달라집니다.

허용 테이블 ID:
  3, 34950, 34952, 34954, 34955, 34956, 34957, 34958
"""

import logging
import math
import struct
from typing import Any, List, Optional, Tuple

from tlv.transformer_v0 import TransformerV0
from tlv.transformer_v1 import TransformerV1

logger = logging.getLogger(__name__)

# 허용된 테이블 ID 목록
# Go: var AllowedTable = []int{3, 34950, 34952, 34954, 34955, 34956, 34957, 34958}
ALLOWED_TABLE = [3, 34950, 34952, 34954, 34955, 34956, 34957, 34958]

# 표준화과제 LoRa 프로토콜(Object ID 34959 / 0x888F, 고정 40바이트 Big-Endian) 상수
FIXED_TABLE_34959 = 34959
FIXED_34959_LEN = 40
_GAS_SENTINELS = {10000: "error", 20000: "busy", 30000: "timeout"}
_MEMS_SENTINELS = {1000000: "error", 2000000: "busy", 30000000: "timeout"}


def _crc16_ccitt_false(payload: bytes) -> int:
    """34959 고정 프레임 무결성 검증용 CRC-16/CCITT-FALSE(poly=0x1021, init=0xFFFF)를 계산한다."""
    crc = 0xFFFF
    for byte in payload:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _decode_fixed_34959(buffer: bytes) -> "ParsedData":
    """Object 34959(0x888F) DGM10 가스 + LSM6DSO 6축 MEMS 고정 40바이트 프레임을 디코딩한다.

    규격서 제약:
      - 에러 센티넬(가스 10000/20000/30000, MEMS 1000000/2000000/30000000)은 실제 측정치에서 제외해 오경보를 막는다.
      - LSM6DSO Acc 측정 실패 시 온도·자이로·기울기를 모두 에러 처리한다.
      - 정상 중력 범위(0.5g~1.5g)에서는 장착 기준축(+Y=1G) 대비 경사각(angle_x_deg, angle_y_deg, tilt_deg)을 환산한다.
    """
    if len(buffer) != FIXED_34959_LEN:
        raise ValueError(
            f"invalid t34959 length: expected {FIXED_34959_LEN} bytes, got {len(buffer)}"
        )

    expected_crc = _crc16_ccitt_false(buffer[:38])
    actual_crc = struct.unpack(">H", buffer[38:40])[0]
    if actual_crc != expected_crc:
        raise ValueError(
            f"t34959 CRC16 mismatch: expected 0x{expected_crc:04x}, got 0x{actual_crc:04x}"
        )

    (
        _obj_id,
        co_raw,
        o2_raw,
        h2s_raw,
        co2_raw,
        temp_raw,
        acc_x_mg,
        acc_y_mg,
        acc_z_mg,
        gyro_x_mdps,
        gyro_y_mdps,
        gyro_z_mdps,
        reserved_raw,
        crc_raw,
    ) = struct.unpack(">HHHHHhiiiiiiHH", buffer)

    data: dict[str, Any] = {"tableName": "t34959"}

    if co_raw in _GAS_SENTINELS or co_raw > 10000:
        data["co_status"] = _GAS_SENTINELS.get(co_raw, "out_of_range")
    else:
        data["co_ppm"] = round(co_raw * 0.1, 1)
        data["co_status"] = "ok"

    if o2_raw in _GAS_SENTINELS or o2_raw > 2500:
        data["o2_status"] = _GAS_SENTINELS.get(o2_raw, "out_of_range")
    else:
        data["o2_pct"] = round(o2_raw * 0.01, 2)
        data["o2_status"] = "ok"

    if h2s_raw in _GAS_SENTINELS:
        data["h2s_status"] = _GAS_SENTINELS[h2s_raw]
    else:
        data["h2s_raw"] = h2s_raw

    if co2_raw in _GAS_SENTINELS:
        data["co2_status"] = _GAS_SENTINELS[co2_raw]
    else:
        data["co2_raw"] = co2_raw

    acc_raws = (acc_x_mg, acc_y_mg, acc_z_mg)
    acc_err = next(
        (_MEMS_SENTINELS.get(v, "error") for v in acc_raws if v in _MEMS_SENTINELS or abs(v) >= 1000000),
        None,
    )
    if acc_err is not None:
        # 규격서 부가설명: LSM6DSO Acc 측정 실패 시 온도·자이로도 전부 에러 처리한다.
        data["mems_status"] = acc_err
    else:
        data["mems_status"] = "ok"
        if -4000 <= temp_raw <= 8500:
            data["temperature_c"] = round(temp_raw * 0.01, 2)
        else:
            data["temp_status"] = "out_of_range"

        acc_x_g = round(acc_x_mg / 1000.0, 4)
        acc_y_g = round(acc_y_mg / 1000.0, 4)
        acc_z_g = round(acc_z_mg / 1000.0, 4)
        data["acc_x_g"] = acc_x_g
        data["acc_y_g"] = acc_y_g
        data["acc_z_g"] = acc_z_g

        mag_g = math.sqrt(acc_x_g * acc_x_g + acc_y_g * acc_y_g + acc_z_g * acc_z_g)
        if 0.5 <= mag_g <= 1.5:
            data["angle_x_deg"] = round(math.degrees(math.atan2(acc_x_g, acc_y_g)), 2)
            data["angle_y_deg"] = round(math.degrees(math.atan2(acc_z_g, acc_y_g)), 2)
            data["tilt_deg"] = round(
                math.degrees(math.atan2(math.hypot(acc_x_g, acc_z_g), acc_y_g)),
                2,
            )

        gyro_raws = (gyro_x_mdps, gyro_y_mdps, gyro_z_mdps)
        gyro_err = next(
            (_MEMS_SENTINELS.get(v, "error") for v in gyro_raws if v in _MEMS_SENTINELS or abs(v) >= 1000000),
            None,
        )
        if gyro_err is not None:
            data["gyro_status"] = gyro_err
        else:
            data["gyro_x_dps"] = round(gyro_x_mdps / 1000.0, 3)
            data["gyro_y_dps"] = round(gyro_y_mdps / 1000.0, 3)
            data["gyro_z_dps"] = round(gyro_z_mdps / 1000.0, 3)

    data["reserved"] = reserved_raw
    data["crc16"] = f"0x{crc_raw:04x}"
    return ParsedData("t34959", data)


class TLVItem:
    """
    단일 TLV 아이템 (Type-Length-Value의 파싱 결과)
    Go: type TLVItem struct { ID int; Value interface{} }

    - id    : TLV 리소스 ID (정수)
    - value : 파싱된 값 (타입: bool, float, str, int, bytes 등)
    """
    def __init__(self, id: int, value: Any):
        self.id = id
        self.value = value

    def to_dict(self) -> dict:
        return {"id": self.id, "value": self.value}


class ParsedData:
    """
    TLV 파싱 결과 컨테이너
    Go: type ParsedData struct { TableName string; Data map[string]interface{} }

    - table_name : "t34950" 형태의 테이블 이름 문자열
    - data       : 파싱된 필드명:값 딕셔너리
    """
    def __init__(self, table_name: str, data: dict):
        self.table_name = table_name
        self.data = data


class Parser:
    """
    LwM2M TLV 파서 메인 클래스
    Go: type Parser struct { transformerV0 *TransformerV0; transformerV1 *TransformerV1 }
    """

    def __init__(self):
        """
        Go: func NewParser() *Parser
        트랜스포머 두 버전을 모두 생성하여 보유합니다.
        """
        self._transformer_v0 = TransformerV0()
        self._transformer_v1 = TransformerV1()

    def decode_lwm2m_tlv(self, buffer: bytes, start_index: int) -> Optional[ParsedData]:
        """
        LwM2M TLV 바이너리 데이터를 파싱합니다.
        Go: func (p *Parser) DecodeLwM2MTLV(buffer []byte, startIndex int) (*ParsedData, error)

        Args:
            buffer      : 수신된 바이너리 페이로드 전체
            start_index : TLV 데이터 시작 오프셋 (보통 8)

        Returns:
            ParsedData 또는 None (파싱 실패 / 허용되지 않은 테이블)
        """
        if len(buffer) < 7:
            raise ValueError(f"buffer too short: expected at least 7 bytes, got {len(buffer)}")

        # 바이트 0..1이 0x888F(34959)이면 8바이트 LoRa 헤더 없는 40바이트 고정 프로토콜로 디코딩한다.
        if struct.unpack(">H", buffer[:2])[0] == FIXED_TABLE_34959:
            return _decode_fixed_34959(buffer)

        # 바이트 5,6에서 테이블 ID 추출 (Big-Endian uint16)
        # Go: decimalValue := int(binary.BigEndian.Uint16([]byte{buffer[5], buffer[6]}))
        decimal_value = struct.unpack(">H", bytes([buffer[5], buffer[6]]))[0]

        # 테이블 허용 여부 확인
        if not _is_table_allowed(decimal_value):
            raise ValueError(f"table {decimal_value} not allowed")

        # 구버전 여부: 첫 바이트가 ASCII '1' (0x31) 이면 구버전
        # Go: oldVersion := len(buffer) > 0 && buffer[0] == '1'
        old_version = len(buffer) > 0 and buffer[0] == ord('1')

        return self._decode_tlv(decimal_value, buffer[start_index:], old_version)

    def _decode_tlv(self, table_name: int, buffer: bytes, old_version: bool) -> Optional[ParsedData]:
        """
        테이블별 TLV 디코딩 내부 로직
        Go: func (p *Parser) decodeTLV(tableName int, buffer []byte, oldVersion bool) (*ParsedData, error)
        """
        # 구버전에서 테이블 3은 지원하지 않음
        if old_version and table_name == 3:
            raise ValueError("table 3 not supported for old version")

        # 구버전 34952 → 34954로 테이블 변환
        # Go: if tableName == 34952 && oldVersion { tableName = 34954 }
        if table_name == 34952 and old_version:
            table_name = 34954

        # TLV 아이템 파싱
        tlv_items = self._parse_tlv_items(table_name, buffer)

        # 기본 데이터 구조
        data = {"tableName": f"t{table_name}"}

        # 버전에 따른 트랜스포머 선택
        if old_version:
            transformed_data = self._transformer_v1.transform(table_name, data, tlv_items)
        else:
            transformed_data = self._transformer_v0.transform(table_name, data, tlv_items)

        return ParsedData(
            table_name=transformed_data["tableName"],
            data=transformed_data,
        )

    def _parse_tlv_items(self, table_name: int, buffer: bytes) -> List[TLVItem]:
        """
        버퍼에서 TLV 아이템 목록을 순차적으로 파싱
        Go: func (p *Parser) parseTLVItems(tableName int, buffer []byte) ([]TLVItem, error)
        """
        items: List[TLVItem] = []
        index = 0

        while index < len(buffer):
            if index >= len(buffer):
                break

            type_byte = buffer[index]
            index += 1

            # ID 읽기
            # Go: if typeByte != 0xe4 { id = int(buffer[index]) } else { id = BigEndian.Uint16(...) }
            if type_byte != 0xe4:
                if index >= len(buffer):
                    raise ValueError("buffer overflow while reading ID")
                id_ = buffer[index]
                index += 1
            else:
                if index + 1 >= len(buffer):
                    raise ValueError("buffer overflow while reading 16-bit ID")
                id_ = struct.unpack(">H", buffer[index:index + 2])[0]
                index += 2

            # 값 읽기
            try:
                value, value_length = self._read_value(table_name, id_, type_byte, buffer, index)
            except Exception as e:
                logger.warning(f"Warning: failed to read value for type {type_byte:02x}, id {id_}: {e}")
                continue

            index += value_length
            items.append(TLVItem(id=id_, value=value))

        return items

    def _read_value(self, table_name: int, id_: int, type_byte: int, buffer: bytes, index: int) -> Tuple[Any, int]:
        """
        타입 바이트에 따라 버퍼에서 값을 읽음
        Go: func (p *Parser) readValue(tableName int, id int, typeByte byte, buffer []byte, index int) (interface{}, int, error)

        타입 바이트 의미:
          0xc1 : 1바이트 값 (bool 또는 특수 정수)
          0xc2 : 2바이트 문자열
          0xc3 : 3바이트 문자열
          0xc4 : 4바이트 float32 (또는 uint32)
          0xc5 : 5바이트 문자열
          0xe4 : 4바이트 Unix timestamp (uint32)

        Returns:
            (value, value_length) 튜플
        """
        if type_byte == 0xc1:  # 1바이트 값
            if index >= len(buffer):
                raise ValueError("buffer overflow for 1-byte value")
            # 테이블 3의 특수 처리
            if table_name == 3:
                if id_ == 9:
                    return float(buffer[index]), 1
                if id_ == 16:
                    return chr(buffer[index]), 1
            # 일반: 0이 아니면 True
            return buffer[index] != 0, 1

        elif type_byte == 0xc2:  # 2바이트 문자열
            if index + 1 >= len(buffer):
                raise ValueError("buffer overflow for 2-byte value")
            return buffer[index:index + 2].decode("latin-1", errors="replace"), 2

        elif type_byte == 0xc3:  # 3바이트 문자열
            if index + 2 >= len(buffer):
                raise ValueError("buffer overflow for 3-byte value")
            return buffer[index:index + 3].decode("latin-1", errors="replace"), 3

        elif type_byte == 0xc4:  # 4바이트 float32 또는 uint32
            if index + 3 >= len(buffer):
                raise ValueError("buffer overflow for 4-byte value")

            bits = struct.unpack(">I", buffer[index:index + 4])[0]  # Big-Endian uint32

            # 테이블 3, ID=3: 문자열로 처리
            if table_name == 3 and id_ == 3:
                return buffer[index:index + 4].decode("latin-1", errors="replace"), 4

            # 테이블 34955: uint32 그대로 반환
            if table_name == 34955:
                return bits, 4

            # 일반: IEEE 754 float32로 해석
            # Go: math.Float32frombits(bits)
            value = struct.unpack(">f", buffer[index:index + 4])[0]
            return float(value), 4

        elif type_byte == 0xc5:  # 5바이트 문자열
            if index + 4 >= len(buffer):
                raise ValueError("buffer overflow for 5-byte value")
            return buffer[index:index + 5].decode("latin-1", errors="replace"), 5

        elif type_byte == 0xe4:  # 4바이트 Unix timestamp
            if index + 3 >= len(buffer):
                raise ValueError("buffer overflow for timestamp")
            # Go: int64(binary.BigEndian.Uint32(buffer[index:index+4]))
            timestamp = struct.unpack(">I", buffer[index:index + 4])[0]
            return int(timestamp), 4

        else:
            raise ValueError(f"unknown type byte: {type_byte:02x}")


def _is_table_allowed(table_id: int) -> bool:
    """
    테이블 ID가 허용 목록에 있는지 확인
    Go: func isTableAllowed(tableID int) bool
    """
    return table_id in ALLOWED_TABLE
