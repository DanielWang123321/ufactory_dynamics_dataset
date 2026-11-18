"""Offline unit tests for TCP 30000 804-byte decoding and streaming parser."""

from __future__ import annotations

import socket
import struct
import threading
import time

import numpy as np
import pytest
from xarm.x3.report import ReportDataStructure

from ufactory_dynamics_dataset.rt30000 import (
    RT30000_PACKET_BYTES,
    RT30000Recorder,
    RT30000StreamParser,
    decode_rt30000_packet,
    packets_to_arrays,
)


def _pack_rt30000_frame(
    *,
    timestamp_us: int,
    state: int,
    mode: int,
    cmd_num: int,
    vecs: np.ndarray,
) -> bytes:
    buf = bytearray(RT30000_PACKET_BYTES)
    struct.pack_into(">IQBH", buf, 0, RT30000_PACKET_BYTES, timestamp_us, (mode << 4) | state, cmd_num)
    struct.pack_into("<56f", buf, 32, *vecs.astype(np.float32).ravel().tolist())
    return bytes(buf)


def test_decode_matches_xarm_report_structure() -> None:
    vecs = np.arange(56, dtype=np.float32).reshape(8, 7) * np.float32(0.05) - np.float32(0.5)
    raw = _pack_rt30000_frame(timestamp_us=123456789012, state=2, mode=1, cmd_num=42, vecs=vecs)

    pkt = decode_rt30000_packet(raw, host_mono_ns=999)
    sdk_struct = ReportDataStructure.create(30000, is_radian=True)
    sdk_struct.update(raw)

    assert pkt.timestamp_us == sdk_struct.timestamp == 123456789012
    assert pkt.state == sdk_struct.state == 2
    assert pkt.mode == sdk_struct.mode == 1
    assert pkt.cmd_num == sdk_struct.cmd_num == 42
    assert pkt.host_mono_ns == 999
    np.testing.assert_allclose(pkt.target_q, sdk_struct.target_joint_angle, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.target_qd, sdk_struct.target_joint_velocity, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.target_qdd, sdk_struct.target_joint_acceleration, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.actual_q, sdk_struct.actual_joint_angle, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.actual_qd, sdk_struct.actual_joint_velocity, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.actual_qdd, sdk_struct.actual_joint_acceleration, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.actual_current, sdk_struct.actual_joint_current, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pkt.estimated_tau, sdk_struct.estimated_joint_torque, rtol=0, atol=1e-6)


def test_stream_parser_handles_half_and_coalesced_packets() -> None:
    vecs1 = np.ones((8, 7), dtype=np.float32) * np.float32(0.25)
    vecs2 = np.ones((8, 7), dtype=np.float32) * np.float32(-0.75)
    f1 = _pack_rt30000_frame(timestamp_us=1000, state=2, mode=0, cmd_num=1, vecs=vecs1)
    f2 = _pack_rt30000_frame(timestamp_us=5000, state=1, mode=1, cmd_num=2, vecs=vecs2)
    combined = f1 + f2

    parser = RT30000StreamParser()
    out = []
    for s, e in ((0, 3), (3, 17), (17, 900), (900, 1608)):
        out.extend(parser.feed(combined[s:e], host_mono_ns=10 + s))
    assert len(out) == 2
    assert out[0].timestamp_us == 1000
    assert out[1].timestamp_us == 5000

    arrs = packets_to_arrays([("seg0", out[0]), ("seg0", out[1])], dof=6)
    assert arrs["actual_q"].shape == (2, 6)
    assert arrs["estimated_tau"].shape == (2, 6)


def test_stream_parser_rejects_corrupt_header() -> None:
    parser = RT30000StreamParser()
    with pytest.raises(RuntimeError, match="lost sync"):
        parser.feed(struct.pack(">I", 99999) + b"\x00" * 16)


def test_recorder_loopback_drain_and_stop() -> None:
    vecs = np.ones((8, 7), dtype=np.float32) * np.float32(0.1)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    stop_srv = threading.Event()

    def _serve() -> None:
        conn, _ = srv.accept()
        with conn:
            ts = 1000
            while not stop_srv.is_set():
                frame = _pack_rt30000_frame(timestamp_us=ts, state=2, mode=0, cmd_num=0, vecs=vecs)
                try:
                    conn.sendall(frame)
                except OSError:
                    break
                ts += 4000
                time.sleep(0.004)

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        with RT30000Recorder("127.0.0.1", port=port, timeout_s=2.0) as rec:
            rec.set_segment("loopback")
            time.sleep(0.08)
            rec.set_segment(None)
            assert rec.latest() is not None
            rows = rec.drain_records()
            assert len(rows) >= 5
            assert all(seg == "loopback" for seg, _ in rows)
    finally:
        stop_srv.set()
        th.join(timeout=1.0)
        srv.close()
