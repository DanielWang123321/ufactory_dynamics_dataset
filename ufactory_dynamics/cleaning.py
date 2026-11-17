"""Segment-wise signal cleaning, zero-phase Butterworth filtering, and command alignment."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.signal import butter, sosfiltfilt


def iter_contiguous_segments(segment_ids: np.ndarray) -> Iterator[tuple[str, int, int]]:
    """Yield ``(segment_id, start_idx, end_idx)`` for each contiguous segment block."""
    n = len(segment_ids)
    if n == 0:
        return
    start = 0
    cur = str(segment_ids[0])
    for idx in range(1, n):
        val = str(segment_ids[idx])
        if val != cur:
            yield cur, start, idx
            cur = val
            start = idx
    yield cur, start, n


def clean_and_differentiate(
    arrays: dict[str, np.ndarray],
    *,
    cutoff_hz: float = 10.0,
    order: int = 4,
) -> dict[str, np.ndarray]:
    """Add ``qd_filt`` and ``qdd_filt`` via per-segment zero-phase Butterworth differentiation.

    Raw controller fields (``actual_q``, ``actual_qd``, ``actual_qdd``, etc.) are preserved untouched.
    """
    ts_all = np.asarray(arrays["timestamp_us"], dtype=np.int64)
    segs = np.asarray(arrays["segment_id"], dtype=str)
    q_all = np.asarray(arrays["actual_q"], dtype=np.float64)
    qd_raw = np.asarray(arrays["actual_qd"], dtype=np.float64)
    qdd_raw = np.asarray(arrays["actual_qdd"], dtype=np.float64)

    n_rows, dof = q_all.shape
    qd_filt = np.empty((n_rows, dof), dtype=np.float64)
    qdd_filt = np.empty((n_rows, dof), dtype=np.float64)

    for seg_name, start, end in iter_contiguous_segments(segs):
        n = end - start
        ts = ts_all[start:end]
        q_seg = q_all[start:end]
        if n < 3:
            qd_filt[start:end] = qd_raw[start:end]
            qdd_filt[start:end] = qdd_raw[start:end]
            continue

        dt_us = np.diff(ts)
        if np.any(dt_us <= 0):
            raise ValueError(f"non-monotonic timestamp_us inside segment {seg_name!r}")

        t_s = (ts - ts[0]).astype(np.float64) * 1e-6
        med_dt_s = float(np.median(dt_us)) * 1e-6
        fs_hz = 1.0 / med_dt_s if med_dt_s > 0 else 250.0

        if n >= 32 and fs_hz > 2.2 * cutoff_hz and t_s[-1] > 0.0:
            # Resample onto a uniform grid before filtering/differentiation so
            # packet timestamp jitter does not amplify derivative noise.
            t_u = np.linspace(0.0, float(t_s[-1]), n, dtype=np.float64)
            dt_u = float(t_u[1] - t_u[0])
            q_u = np.column_stack([np.interp(t_u, t_s, q_seg[:, j]) for j in range(dof)])
            sos = butter(order, cutoff_hz, btype="low", fs=1.0 / dt_u, output="sos")
            q_smooth = sosfiltfilt(sos, q_u, axis=0)
            qd_u = np.gradient(q_smooth, dt_u, axis=0, edge_order=2)
            qdd_u = np.gradient(qd_u, dt_u, axis=0, edge_order=2)
            qd_seg = np.column_stack([np.interp(t_s, t_u, qd_u[:, j]) for j in range(dof)])
            qdd_seg = np.column_stack([np.interp(t_s, t_u, qdd_u[:, j]) for j in range(dof)])
        else:
            qd_seg = np.gradient(q_seg, t_s, axis=0, edge_order=2)
            qdd_seg = np.gradient(qd_seg, t_s, axis=0, edge_order=1 if n < 4 else 2)

        qd_filt[start:end] = qd_seg
        qdd_filt[start:end] = qdd_seg

    out = dict(arrays)
    out["qd_filt"] = qd_filt
    out["qdd_filt"] = qdd_filt
    return out


def align_cmd_stream(
    packet_host_ns: np.ndarray,
    cmd_log: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    *,
    dof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate host-sent analytical ``(cmd_q, cmd_qd, cmd_qdd)`` onto packet timestamps."""
    if not cmd_log:
        raise ValueError("empty command log for dynamic stream alignment")
    cmd_t = np.asarray([row[0] for row in cmd_log], dtype=np.float64)
    pkt_t = np.asarray(packet_host_ns, dtype=np.float64)
    q_mat = np.vstack([row[1][:dof] for row in cmd_log])
    qd_mat = np.vstack([row[2][:dof] for row in cmd_log])
    qdd_mat = np.vstack([row[3][:dof] for row in cmd_log])

    n_pkt = len(pkt_t)
    cmd_q = np.empty((n_pkt, dof), dtype=np.float64)
    cmd_qd = np.empty((n_pkt, dof), dtype=np.float64)
    cmd_qdd = np.empty((n_pkt, dof), dtype=np.float64)
    for j in range(dof):
        cmd_q[:, j] = np.interp(pkt_t, cmd_t, q_mat[:, j])
        cmd_qd[:, j] = np.interp(pkt_t, cmd_t, qd_mat[:, j])
        cmd_qdd[:, j] = np.interp(pkt_t, cmd_t, qdd_mat[:, j])
    return cmd_q, cmd_qd, cmd_qdd
