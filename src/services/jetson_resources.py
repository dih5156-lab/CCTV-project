"""프로세스 실행이나 장치 설정 변경 없이 Jetson 호스트 자원을 읽는다."""

# 구형 JetPack의 Python에서도 최신 타입 표기를 실행 시 평가하지 않는다.
from __future__ import annotations

import collections
import threading
import time
from pathlib import Path


class JetsonResourceCollector:
    """CPU 구간 사용률·가용 메모리 기반 사용률·Orin GPU 사용률을 수집한다."""

    def __init__(
        self,
        *,
        proc_root: Path = Path("/proc"),
        sys_root: Path = Path("/sys"),
        gpu_window_seconds: float = 0.0,
        gpu_interval_seconds: float = 0.1,
        clock=time.monotonic,
    ):
        self.proc_root = Path(proc_root)
        self.sys_root = Path(sys_root)
        self.previous_cpu = None
        # sysfs gpu/load는 읽는 순간의 엔진 점유라 저클럭 1채널도 0%↔96%로 출렁인다.
        # 창 길이가 0보다 크면 별도 스레드가 짧은 주기로 읽은 신선한 값들의 평균을 보고한다(0이면 기존 단일 읽기).
        if not 0 <= gpu_window_seconds <= 10 or not 0.02 <= gpu_interval_seconds <= 1:
            raise ValueError("invalid GPU averaging window")
        self.gpu_window = gpu_window_seconds
        self.gpu_interval = gpu_interval_seconds
        self.clock = clock
        self._gpu_samples = collections.deque()
        self._gpu_lock = threading.Lock()
        self._gpu_thread = None

    def _cpu_percent(self) -> float | None:
        try:
            with (self.proc_root / "stat").open() as stream:
                fields = stream.readline(4096).split()
            if fields[0] != "cpu" or len(fields) < 9:
                raise ValueError("invalid aggregate CPU counters")
            # guest는 user/nice에 포함되므로 앞의 8개 카운터만 합산한다.
            current = tuple(int(value) for value in fields[1:9])
            if any(value < 0 for value in current):
                raise ValueError("negative CPU counter")
        except (OSError, ValueError, IndexError, UnicodeError):
            self.previous_cpu = None
            return None
        previous, self.previous_cpu = self.previous_cpu, current
        if previous is None:
            return None
        deltas = [now - before for now, before in zip(current, previous)]
        total = sum(deltas)
        # 첫 표본·카운터 역행·무진행은 0%로 오인하지 않고 다음 구간부터 복구한다.
        if min(deltas) < 0 or total <= 0:
            return None
        return round(100 * (total - deltas[3] - deltas[4]) / total, 2)

    def _memory_percent(self) -> float | None:
        try:
            values = {}
            for line in (self.proc_root / "meminfo").read_text().splitlines():
                fields = line.split()
                if fields and fields[0] in ("MemTotal:", "MemAvailable:"):
                    if len(fields) != 3 or fields[2] != "kB":
                        raise ValueError("invalid memory counter")
                    values[fields[0]] = int(fields[1])
            total, available = values["MemTotal:"], values["MemAvailable:"]
            if total <= 0 or not 0 <= available <= total:
                return None
            # 회수 가능한 캐시를 모두 사용 중으로 세지 않도록 MemAvailable을 쓴다.
            return round(100 * (total - available) / total, 2)
        except (OSError, ValueError, KeyError, UnicodeError):
            return None

    def _gpu_percent(self) -> float | None:
        # Orin의 JetPack/커널별 읽기 경로만 시도하며 권한이나 클럭은 바꾸지 않는다.
        for relative in (
            "devices/platform/17000000.gpu/load",
            "devices/platform/bus@0/17000000.gpu/load",
            "devices/platform/17000000.ga10b/load",
            "devices/platform/bus@0/17000000.ga10b/load",
        ):
            try:
                value = int((self.sys_root / relative).read_text().strip())
                if 0 <= value <= 1000:
                    return value / 10
            except (OSError, ValueError, UnicodeError):
                continue
        return None

    def _gpu_loop(self):
        while True:
            value = self._gpu_percent()
            now = self.clock()
            with self._gpu_lock:
                # 읽기 실패는 평균에 0으로 섞지 않고 해당 시점을 건너뛴다.
                if value is not None:
                    self._gpu_samples.append((now, value))
                while self._gpu_samples and now - self._gpu_samples[0][0] > self.gpu_window:
                    self._gpu_samples.popleft()
            time.sleep(self.gpu_interval)

    def _gpu_average(self) -> float | None:
        if self._gpu_thread is None:
            self._gpu_thread = threading.Thread(target=self._gpu_loop, name="gpu-load-sampler", daemon=True)
            self._gpu_thread.start()
        now = self.clock()
        with self._gpu_lock:
            fresh = [value for stamp, value in self._gpu_samples if now - stamp <= self.gpu_window]
        # 창의 절반 이상이 채워지지 않은 기동 직후·읽기 장애는 과거값 대신 미수집(null)으로 남긴다.
        if len(fresh) < max(2, int(self.gpu_window / self.gpu_interval / 2)):
            return None
        return round(sum(fresh) / len(fresh), 1)

    def sample(self) -> dict:
        """미수집·읽기 실패는 null로 남겨 가짜 정상값과 이전 값을 보고하지 않는다."""
        return {
            "cpu_percent": self._cpu_percent(),
            "memory_percent": self._memory_percent(),
            "gpu_percent": self._gpu_average() if self.gpu_window else self._gpu_percent(),
            "network_rx_bytes_per_second": None,
            "network_tx_bytes_per_second": None,
        }
