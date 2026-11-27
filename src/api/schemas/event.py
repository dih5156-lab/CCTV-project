"""이벤트/알림 관련 Pydantic 스키마."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, computed_field

# EventType 을 str,Enum 으로 직접 재사용 — 중복 정의 제거
from ...core.events import EventType as EventTypeOut  # noqa: F401  (re-export)

# ---------------------------------------------------------------------------
# Enum re-exports (서버팀은 이 값들을 사용한다)
# ---------------------------------------------------------------------------


class SeverityOut(str, Enum):
    CRITICAL = "critical"
    WARNING = "warning"
    NORMAL = "normal"
    LOW = "low"


# ---------------------------------------------------------------------------
# 요청 스키마
# ---------------------------------------------------------------------------


class BboxIn(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class AlertIn(BaseModel):
    """POST /api/v1/alerts 요청 바디."""

    # 생산자 ID를 중계 중 버리지 않아 재전달도 같은 사건으로 처리한다.
    event_id: Optional[str] = Field(default=None, min_length=1)
    camera_id: str = Field(min_length=1, max_length=128)
    event_type: EventTypeOut
    severity: SeverityOut = SeverityOut.NORMAL
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp: float = Field(description="Unix epoch (초)")
    bbox: Optional[BboxIn] = None
    object_id: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# 응답 스키마
# ---------------------------------------------------------------------------


class BboxOut(BaseModel):
    x: int
    y: int
    width: int
    height: int


class EventOut(BaseModel):
    """단일 탐지 이벤트 응답."""

    id: Optional[int] = None
    event_id: Optional[str] = None
    camera_id: Optional[str] = None
    event_type: str
    severity: str
    confidence: float
    timestamp: float
    bbox: Optional[BboxOut] = None
    object_id: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None
    received_at: Optional[datetime] = None
    priority: int = Field(default=20, ge=0)
    risk_level: str = "normal"
    risk_score: int = Field(default=0, ge=0, le=100)
    review_status: Optional[str] = None
    reviewed_at: Optional[datetime] = None

    @computed_field
    @property
    def object_id_text(self) -> Optional[str]:
        """브라우저에서도 uint64 추적 ID를 정확히 읽도록 십진 문자열을 제공한다."""
        return str(self.object_id) if self.object_id is not None else None


class AlertAccepted(BaseModel):
    """POST /api/v1/alerts 성공 응답."""

    accepted: bool = True
    event_type: str
    camera_id: str
