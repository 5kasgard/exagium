"""Packing and Python/NumPy evaluators for MAGIC_CAS1 (label-linear -> label-gbdt) cascades.

Stdlib-only for packing, binary parsing, and reference Python evaluation; reuses distill/optdigits.py
meter_c_binary without duplicating cachegrind metering.
"""
import os, struct, sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from distill.optdigits import _read_records_bytes, meter_c_binary  # noqa: E402, F401

MAGIC_CAS1 = 0x31534143
MAGIC_TBL1 = 0x54424C31
MAGIC_GBDT = 0x31544447


def write_records(path, items):
    """Write byte-record stream (<I length + payload bytes per item)."""
    with open(path, "wb") as fh:
        for item in items:
            b = bytes(item)
            fh.write(struct.pack("<I", len(b)) + b)


def read_records(path):
    """Read record payloads from a .rec file."""
    return _read_records_bytes(path)


def _load_bytes(raw_or_path):
    if isinstance(raw_or_path, (bytes, bytearray)):
        return bytes(raw_or_path)
    with open(raw_or_path, "rb") as fh:
        return fh.read()


def parse_linear_weights(raw_or_path):
    """Unpack label-linear weights (0x54424C31, H==0) -> dict(d, H, C, T, b1)."""
    raw = _load_bytes(raw_or_path)
    if len(raw) < 16:
        raise ValueError("linear weights too short")
    magic, d, h, c = struct.unpack_from("<4i", raw, 0)
    if magic != MAGIC_TBL1 or h != 0 or d < 1 or not (2 <= c <= 256):
        raise ValueError(f"bad linear header: magic={hex(magic)} d={d} H={h} C={c}")
    n_t = d * 256 * c
    expected = 16 + 4 * (n_t + c)
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes for linear weights, got {len(raw)}")
    vals = struct.unpack_from(f"<{n_t + c}f", raw, 16)
    t_flat = vals[:n_t]
    b1 = list(vals[n_t:])
    return {"d": d, "H": h, "C": c, "T": t_flat, "b1": b1}


def parse_gbdt_weights(raw_or_path):
    """Unpack label-gbdt weights (0x31544447) -> dict(C, nt, nn, nl, base, nodes, roots, leaves)."""
    raw = _load_bytes(raw_or_path)
    if len(raw) < 20:
        raise ValueError("gbdt weights too short")
    magic, c, nt, nn, nl = struct.unpack_from("<5i", raw, 0)
    if magic != MAGIC_GBDT or not (2 <= c <= 256) or nt < 0 or nn < 1 or nl < 1:
        raise ValueError(f"bad gbdt header: magic={hex(magic)} C={c} nt={nt} nn={nn} nl={nl}")
    expected = 20 + 4 * c + 12 * nn + 4 * nt + 4 * nl * c
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes for gbdt weights, got {len(raw)}")
    off = 20
    base = list(struct.unpack_from(f"<{c}f", raw, off))
    off += 4 * c
    nodes = []
    for _ in range(nn):
        f, thr, _pad, l, r = struct.unpack_from("<hBBii", raw, off)
        nodes.append((f, thr, l, r))
        off += 12
    roots = list(struct.unpack_from(f"<{nt}i", raw, off)) if nt else []
    off += 4 * nt
    leaves_flat = struct.unpack_from(f"<{nl * c}f", raw, off)
    leaves = [list(leaves_flat[i * c:(i + 1) * c]) for i in range(nl)]
    return {"C": c, "nt": nt, "nn": nn, "nl": nl, "base": base, "nodes": nodes, "roots": roots, "leaves": leaves}


def pack_cascade_weights(tau, lin_bytes, gbdt_bytes, out_path):
    """Validate linear + gbdt blobs match on C and pack into MAGIC_CAS1 binary."""
    w_lin = parse_linear_weights(lin_bytes)
    w_gbdt = parse_gbdt_weights(gbdt_bytes)
    if w_lin["C"] != w_gbdt["C"]:
        raise ValueError(f"class mismatch: linear C={w_lin['C']} != gbdt C={w_gbdt['C']}")
    lb = _load_bytes(lin_bytes)
    gb = _load_bytes(gbdt_bytes)
    hdr = struct.pack("<IfII", MAGIC_CAS1, float(tau), len(lb), len(gb))
    with open(out_path, "wb") as fh:
        fh.write(hdr + lb + gb)
    return out_path


def _top2_pred_margin(scores):
    best = 0
    best_v = scores[0]
    second_v = -3.402823466e38
    for c in range(1, len(scores)):
        v = scores[c]
        if v > best_v:
            second_v = best_v
            best_v = v
            best = c
        elif v > second_v:
            second_v = v
    return best, best_v - second_v


def eval_linear_python(w_lin, items):
    """Pure-Python evaluator matching label-linear/infer.c; returns (preds, margins)."""
    d, c = w_lin["d"], w_lin["C"]
    t_flat, b1 = w_lin["T"], w_lin["b1"]
    preds, margins = [], []
    for xi in items:
        sc = list(b1)
        for j in range(d):
            base = (j * 256 + xi[j]) * c
            for k in range(c):
                sc[k] += t_flat[base + k]
        best, margin = _top2_pred_margin(sc)
        preds.append(best)
        margins.append(margin)
    return preds, margins


def eval_gbdt_python(w_gbdt, items):
    """Pure-Python evaluator matching label-gbdt/infer.c; returns preds."""
    c = w_gbdt["C"]
    base, nodes, roots, leaves = w_gbdt["base"], w_gbdt["nodes"], w_gbdt["roots"], w_gbdt["leaves"]
    preds = []
    for xi in items:
        s = list(base)
        for r in roots:
            idx = r
            steps = 0
            while nodes[idx][0] >= 0:
                steps += 1
                if steps > 64:
                    raise ValueError("tree depth exceeded 64")
                f, thr, l, rnode = nodes[idx]
                idx = l if xi[f] <= thr else rnode
            leaf = leaves[nodes[idx][2]]
            for k in range(c):
                s[k] += leaf[k]
        best = 0
        for k in range(1, c):
            if s[k] > s[best]:
                best = k
        preds.append(best)
    return preds


def eval_linear_numpy(w_lin, X):
    """Fast vectorized float32 evaluator matching infer_linear_gbdt.c Stage 1; returns (preds, margins)."""
    import numpy as np

    d, c = w_lin["d"], w_lin["C"]
    t_arr = np.array(w_lin["T"], dtype=np.float32).reshape(d, 256, c)
    b1 = np.array(w_lin["b1"], dtype=np.float32)
    n = X.shape[0]
    sc = np.broadcast_to(b1, (n, c)).copy()
    for j in range(d):
        sc += t_arr[j, X[:, j], :]
    preds = np.argmax(sc, axis=1).astype(np.int64)
    part = np.partition(sc, -2, axis=1)
    margins = (part[:, -1] - part[:, -2]).astype(np.float32)
    return preds.tolist(), margins.tolist()


def eval_gbdt_numpy(w_gbdt, X):
    """Fast batch evaluator matching label-gbdt/infer.c Stage 2; returns preds."""
    import numpy as np

    c = w_gbdt["C"]
    nodes = w_gbdt["nodes"]
    f_arr = np.array([nd[0] for nd in nodes], dtype=np.int32)
    thr_arr = np.array([nd[1] for nd in nodes], dtype=np.uint8)
    l_arr = np.array([nd[2] for nd in nodes], dtype=np.int32)
    r_arr = np.array([nd[3] for nd in nodes], dtype=np.int32)
    leaves = np.array(w_gbdt["leaves"], dtype=np.float32)
    base = np.array(w_gbdt["base"], dtype=np.float32)

    n = X.shape[0]
    row_idx = np.arange(n, dtype=np.int32)
    scores = np.broadcast_to(base, (n, c)).copy()
    for r in w_gbdt["roots"]:
        idx = np.full(n, r, dtype=np.int32)
        for _ in range(65):
            feat = f_arr[idx]
            active = feat >= 0
            if not np.any(active):
                break
            ai = np.flatnonzero(active)
            go_left = X[row_idx[ai], feat[ai]] <= thr_arr[idx[ai]]
            idx[ai] = np.where(go_left, l_arr[idx[ai]], r_arr[idx[ai]])
        scores += leaves[l_arr[idx]]
    return np.argmax(scores, axis=1).astype(np.int64).tolist()
