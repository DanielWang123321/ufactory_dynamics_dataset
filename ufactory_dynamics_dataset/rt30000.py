"""Direct TCP port 30000 (250 Hz real-time report) parser and asynchronous recorder."""

from __future__ import annotations

import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

RT30000_PORT = 30000
RT30000_PACKET_BYTES = 804
_FT_OFFSET_BYTES = 688
_FT_END_BYTES = 736

_STRUCT_HEADER = struct.Struct(">IQBH")  # data_size (4), timestamp_us (8), state_mode (1), cmd_num (2)
_STRUCT_VEC7 = struct.Struct("<7f")
_STRUCT_JOINT_BLOCK = struct.Struct("<56f")  # 8 consecutive 7-float vectors at offset 32..256
_STRUCT_FT_BLOCK = struct.Struct("<12f")  # ft_raw_force (6f) + ft_ext_force (6f) at offset 688..736


@dataclass(frozen=True)
class RT30000Packet:
    """Decoded frame from UFACTORY TCP port 30000."""

    timestamp_us: int
    host_mono_ns: int
    state: int
    mode: int
    cmd_num: int
    target_q: np.ndarray
    target_qd: np.ndarray
    target_qdd: np.ndarray
    actual_q: np.ndarray
    actual_qd: np.ndarray
    actual_qdd: np.ndarray
    actual_current: np.ndarray
    estimated_tau: np.ndarray
    ft_raw_force: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    ft_ext_force: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))


def decode_rt30000_packet(raw: bytes | memoryview, *, host_mono_ns: int = 0) -> RT30000Packet:
    """Decode a single 804-byte TCP 30000 binary frame into radians/Nm/A and optional F/T wrench arrays."""
    if len(raw) < 256:
        raise ValueError(f"RT30000 frame too short: {len(raw)} bytes")
    data_size, timestamp_us, state_mode, cmd_num = _STRUCT_HEADER.unpack_from(raw, 0)
    if data_size != len(raw) and data_size != RT30000_PACKET_BYTES:
        raise ValueError(f"unexpected data_size={data_size} for frame len={len(raw)}")
    vecs = np.asarray(_STRUCT_JOINT_BLOCK.unpack_from(raw, 32), dtype=np.float64).reshape(8, 7)
    if len(raw) >= _FT_END_BYTES:
        ft_vals = np.asarray(_STRUCT_FT_BLOCK.unpack_from(raw, _FT_OFFSET_BYTES), dtype=np.float64)
        ft_raw = ft_vals[:6].copy()
        ft_ext = ft_vals[6:].copy()
    else:
        ft_raw = np.zeros(6, dtype=np.float64)
        ft_ext = np.zeros(6, dtype=np.float64)
    return RT30000Packet(
        timestamp_us=int(timestamp_us),
        host_mono_ns=int(host_mono_ns),
        state=int(state_mode & 0x0F),
        mode=int(state_mode >> 4),
        cmd_num=int(cmd_num),
        target_q=vecs[0].copy(),
        target_qd=vecs[1].copy(),
        target_qdd=vecs[2].copy(),
        actual_q=vecs[3].copy(),
        actual_qd=vecs[4].copy(),
        actual_qdd=vecs[5].copy(),
        actual_current=vecs[6].copy(),
        estimated_tau=vecs[7].copy(),
        ft_raw_force=ft_raw,
        ft_ext_force=ft_ext,
    )


class RT30000StreamParser:
    """Incremental TCP byte-stream framer handling half-packets and coalesced reads."""

    def __init__(self, *, expected_size: int = RT30000_PACKET_BYTES) -> None:
        self._buf = bytearray()
        self._expected_size = int(expected_size)

    def feed(self, chunk: bytes, *, host_mono_ns: int | None = None) -> list[RT30000Packet]:
        """Append incoming bytes and return all complete decoded packets."""
        if not chunk:
            return []
        ts_ns = time.monotonic_ns() if host_mono_ns is None else int(host_mono_ns)
        self._buf.extend(chunk)
        packets: list[RT30000Packet] = []
        offset = 0
        buf_len = len(self._buf)
        while buf_len - offset >= 4:
            pkt_size = struct.unpack_from(">I", self._buf, offset)[0]
            if pkt_size < 256 or pkt_size > 4096:
                raise RuntimeError(f"RT30000 framing lost sync: invalid data_size={pkt_size}")
            if buf_len - offset < pkt_size:
                break
            frame = bytes(self._buf[offset : offset + pkt_size])
            packets.append(decode_rt30000_packet(frame, host_mono_ns=ts_ns))
            offset += pkt_size
        if offset:
            del self._buf[:offset]
        return packets


class RT30000Recorder:
    """Background daemon capturing TCP 30000 packets tagged with the active segment_id."""

    def __init__(self, ip: str, *, port: int = RT30000_PORT, timeout_s: float = 2.0) -> None:
        self.ip = str(ip)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._segment_id: str | None = None
        self._records: list[tuple[str, RT30000Packet]] = []
        self._latest: RT30000Packet | None = None
        self._total_packets = 0
        self._error: Exception | None = None
        self._first_packet_event = threading.Event()

    def start(self) -> None:
        """Connect TCP 30000 and start background receiving thread."""
        if self._thread is not None:
            raise RuntimeError("RT30000Recorder already started")
        sock = socket.create_connection((self.ip, self.port), timeout=self.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(0.25)
        self._sock = sock
        self._stop_event.clear()
        self._first_packet_event.clear()
        self._thread = threading.Thread(target=self._run, name=f"rt30000-{self.ip}", daemon=True)
        self._thread.start()
        if not self._first_packet_event.wait(timeout=self.timeout_s):
            self.stop()
            raise TimeoutError(
                f"No TCP 30000 packet received from {self.ip}:{self.port} within {self.timeout_s}s"
            )

    def _run(self) -> None:
        parser = RT30000StreamParser()
        sock = self._sock
        assert sock is not None
        try:
            while not self._stop_event.is_set():
                try:
                    chunk = sock.recv(8192)
                except socket.timeout:
                    continue
                except OSError:
                    if self._stop_event.is_set():
                        break
                    raise
                if not chunk:
                    if not self._stop_event.is_set():
                        raise ConnectionError("TCP 30000 stream closed by controller")
                    break
                now_ns = time.monotonic_ns()
                packets = parser.feed(chunk, host_mono_ns=now_ns)
                if not packets:
                    continue
                with self._lock:
                    self._latest = packets[-1]
                    self._total_packets += len(packets)
                    seg = self._segment_id
                    if seg is not None:
                        for pkt in packets:
                            self._records.append((seg, pkt))
                self._first_packet_event.set()
        except Exception as exc:
            if not self._stop_event.is_set():
                with self._lock:
                    self._error = exc
        finally:
            self._first_packet_event.set()

    def set_segment(self, segment_id: str | None) -> None:
        """Tag subsequent incoming packets with ``segment_id`` (``None`` pauses recording)."""
        with self._lock:
            self._segment_id = segment_id

    def latest(self) -> RT30000Packet | None:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"RT30000 receiver failed: {self._error}") from self._error
            return self._latest

    def total_packets(self) -> int:
        with self._lock:
            return self._total_packets

    def check_healthy(self) -> None:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"RT30000 receiver failed: {self._error}") from self._error

    def drain_records(self) -> list[tuple[str, RT30000Packet]]:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"RT30000 receiver failed: {self._error}") from self._error
            out = list(self._records)
            self._records.clear()
            return out

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> RT30000Recorder:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


def probe_rt30000(ip: str, *, duration_s: float = 1.0) -> dict[str, Any]:
    """Passively observe TCP 30000 for ``duration_s`` and summarize stream timing."""
    with RT30000Recorder(ip) as rec:
        rec.set_segment("probe")
        time.sleep(max(0.1, duration_s))
        rec.set_segment(None)
        rows = rec.drain_records()
    if len(rows) < 2:
        raise RuntimeError(f"insufficient TCP 30000 samples from {ip}: {len(rows)}")
    ts = np.asarray([pkt.timestamp_us for _, pkt in rows], dtype=np.int64)
    dt = np.diff(ts)
    med_dt = float(np.median(dt))
    return {
        "ip": ip,
        "packets": len(rows),
        "packet_bytes": RT30000_PACKET_BYTES,
        "hz_median": float(1e6 / med_dt) if med_dt > 0 else 0.0,
        "dt_us_min": int(dt.min()),
        "dt_us_median": float(med_dt),
        "dt_us_p99": float(np.percentile(dt, 99)),
        "dt_us_max": int(dt.max()),
        "non_monotonic_count": int(np.sum(dt <= 0)),
        "state": int(rows[-1][1].state),
        "mode": int(rows[-1][1].mode),
        "ft_raw_sample": np.round(rows[-1][1].ft_raw_force, 4).tolist(),
        "ft_ext_sample": np.round(rows[-1][1].ft_ext_force, 4).tolist(),
    }


def packets_to_arrays(
    records: list[tuple[str, RT30000Packet]],
    *,
    dof: int,
    include_ft: bool = False,
) -> dict[str, np.ndarray]:
    """Convert recorded ``(segment_id, RT30000Packet)`` list into dense NumPy arrays."""
    if not records:
        raise ValueError("no RT30000 packets recorded")
    out = {
        "segment_id": np.asarray([seg for seg, _ in records], dtype=str),
        "timestamp_us": np.asarray([p.timestamp_us for _, p in records], dtype=np.int64),
        "host_mono_ns": np.asarray([p.host_mono_ns for _, p in records], dtype=np.int64),
        "state": np.asarray([p.state for _, p in records], dtype=np.int64),
        "mode": np.asarray([p.mode for _, p in records], dtype=np.int64),
        "cmd_num": np.asarray([p.cmd_num for _, p in records], dtype=np.int64),
        "target_q": np.vstack([p.target_q[:dof] for _, p in records]),
        "target_qd": np.vstack([p.target_qd[:dof] for _, p in records]),
        "target_qdd": np.vstack([p.target_qdd[:dof] for _, p in records]),
        "actual_q": np.vstack([p.actual_q[:dof] for _, p in records]),
        "actual_qd": np.vstack([p.actual_qd[:dof] for _, p in records]),
        "actual_qdd": np.vstack([p.actual_qdd[:dof] for _, p in records]),
        "actual_current": np.vstack([p.actual_current[:dof] for _, p in records]),
        "estimated_tau": np.vstack([p.estimated_tau[:dof] for _, p in records]),
    }
    if include_ft:
        out["ft_raw_force"] = np.vstack([p.ft_raw_force for _, p in records])
        out["ft_ext_force"] = np.vstack([p.ft_ext_force for _, p in records])
    return out
