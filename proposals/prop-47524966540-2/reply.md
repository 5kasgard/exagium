```hypothesis
Family: label-fm (Factorization Machine, degree 2, rank r=4).  
Why: Adult income depends on feature interactions (e.g., education×occupation, marital-status×relationship). Linear models miss these; GBDT captures them but costs ~10× more CPU. FM adds only O(d·r) FMA per item (d=14 fields, r=4 → ~60 ops), keeping inference near linear cost while modeling all pairwise interactions.  
Failure: dev accuracy ≤0.8524 (label-linear) or Ir/item >1000.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each of the 14 fields as 256 values. Learns per-field-value linear weight and rank-r latent vector.
Trains on first 80% of train.in (file order), validates on last 20% to pick best epoch, then retrains on all data.
Exports: magic 0x464D4C31, d, r, C, w0, linear[d*256], latent[d*256*r] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
RANK = 4
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(x, w0, linear, latent, r):
    """x: (B, d) uint8. Returns logits (B,)"""
    B, d = x.shape
    lin = w0 + np.sum(linear[np.arange(d), x], axis=1)  # linear[j, x[:,j]]
    # latent: (d, 256, r)
    v = latent[np.arange(d), x]  # (B, d, r)
    sum_v = v.sum(axis=1)        # (B, r)
    sum_v2 = (v * v).sum(axis=1)
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    return lin + inter

def train_fm(x_tr, y_tr, x_va, y_va, d, r, rng):
    n_tr = x_tr.shape[0]
    w0 = 0.0
    linear = np.zeros((d, 256), np.float32)
    latent = rng.normal(0, 0.01, (d, 256, r)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_lat = np.zeros_like(latent)
    v_lat = np.zeros_like(latent)
    t = 0
    best_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb = x_tr[idx]
            yb = y_tr[idx]
            B = len(idx)
            # forward
            v = latent[np.arange(d), xb]          # (B, d, r)
            sum_v = v.sum(axis=1)                 # (B, r)
            sum_v2 = (v * v).sum(axis=1)
            lin_part = w0 + np.sum(linear[np.arange(d), xb], axis=1)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits = lin_part + inter
            p = sigmoid(logits)
            # gradient on logits
            dlogit = (p - yb).astype(np.float32)  # (B,)
            # gradients
            dw0 = dlogit.mean()
            # linear grad per (field, value)
            dlin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(dlin[j], vals, dlogit)
            dlin /= B
            # latent grad per (field, value)
            dlat = np.zeros_like(latent)
            # dlat[b, j, k] = dlogit[b] * (sum_v[b, k] - v[b, j, k])
            for j in range(d):
                vals = xb[:, j]
                for k in range(r):
                    g = dlogit * (sum_v[:, k] - v[:, j, k])
                    np.add.at(dlat[j, :, k], vals, g)
            dlat /= B
            # L2
            dlin += L2 * linear
            dlat += L2 * latent
            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * dw0
            v_w0 = 0.999 * v_w0 + 0.001 * dw0 * dw0
            m_w0_hat = m_w0 / (1 - 0.9 ** t)
            v_w0_hat = v_w0 / (1 - 0.999 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * dlin
            v_lin = 0.999 * v_lin + 0.001 * dlin * dlin
            m_lin_hat = m_lin / (1 - 0.9 ** t)
            v_lin_hat = v_lin / (1 - 0.999 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + 1e-8)
            # latent
            m_lat = 0.9 * m_lat + 0.1 * dlat
            v_lat = 0.999 * v_lat + 0.001 * dlat * dlat
            m_lat_hat = m_lat / (1 - 0.9 ** t)
            v_lat_hat = v_lat / (1 - 0.999 ** t)
            latent -= LR * m_lat_hat / (np.sqrt(v_lat_hat) + 1e-8)
        # validation
        logits_va = fm_forward(x_va, w0, linear, latent, r)
        preds = (logits_va > 0).astype(np.int64)
        acc = (preds == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = (w0, linear.copy(), latent.copy())
    return best_epoch, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # split: last 20% for tuning (file order)
    n_va = n // 5
    n_tr = n - n_va
    x_tr, y_tr = X[:n_tr], y[:n_tr]
    x_va, y_va = X[n_tr:], y[n_tr:]
    rng = np.random.default_rng(SEED)
    best_epoch, best_params = train_fm(x_tr, y_tr, x_va, y_va, d, RANK, rng)
    # retrain on full data for best_epoch epochs
    rng2 = np.random.default_rng(SEED)
    w0 = 0.0
    linear = np.zeros((d, 256), np.float32)
    latent = rng2.normal(0, 0.01, (d, 256, RANK)).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_lat = np.zeros_like(latent)
    v_lat = np.zeros_like(latent)
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng2.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)
            v = latent[np.arange(d), xb]
            sum_v = v.sum(axis=1)
            sum_v2 = (v * v).sum(axis=1)
            lin_part = w0 + np.sum(linear[np.arange(d), xb], axis=1)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits = lin_part + inter
            p = sigmoid(logits)
            dlogit = (p - yb).astype(np.float32)
            dw0 = dlogit.mean()
            dlin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(dlin[j], vals, dlogit)
            dlin /= B
            dlat = np.zeros_like(latent)
            for j in range(d):
                vals = xb[:, j]
                for k in range(RANK):
                    g = dlogit * (sum_v[:, k] - v[:, j, k])
                    np.add.at(dlat[j, :, k], vals, g)
            dlat /= B
            dlin += L2 * linear
            dlat += L2 * latent
            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * dw0
            v_w0 = 0.999 * v_w0 + 0.001 * dw0 * dw0
            m_w0_hat = m_w0 / (1 - 0.9 ** t)
            v_w0_hat = v_w0 / (1 - 0.999 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + 1e-8)
            m_lin = 0.9 * m_lin + 0.1 * dlin
            v_lin = 0.999 * v_lin + 0.001 * dlin * dlin
            m_lin_hat = m_lin / (1 - 0.9 ** t)
            v_lin_hat = v_lin / (1 - 0.999 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + 1e-8)
            m_lat = 0.9 * m_lat + 0.1 * dlat
            v_lat = 0.999 * v_lat + 0.001 * dlat * dlat
            m_lat_hat = m_lat / (1 - 0.9 ** t)
            v_lat_hat = v_lat / (1 - 0.999 ** t)
            latent -= LR * m_lat_hat / (np.sqrt(v_lat_hat) + 1e-8)
    # pack weights
    out = struct.pack("<5i", 0x464D4C31, d, RANK, C, 0)  # last int reserved
    out += struct.pack("<f", w0)
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Each input record is 14 bytes (d=14). Output is one byte: class 0 or 1.
 * Weights format: int32 magic(0x464D4C31), d, r, C, reserved; float w0; float linear[d*256]; float latent[d*256*r]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], r = hd[2], C = hd[3];
    if (d != 14 || r <= 0 || r > 16 || C != 2) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1 + r);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 5);
    float w0 = p[0];
    const float *linear = p + 1;
    const float *latent = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[16], sum_v2[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = w0;
        for (int kk = 0; kk < r; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            logit += linear[(long)j * 256 + val];
            const float *lat = latent + ((long)j * 256 + val) * r;
            for (int kk = 0; kk < r; kk++) {
                float v = lat[kk];
                sum_v[kk] += v;
                sum_v2[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < r; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        logit += 0.5f * inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```