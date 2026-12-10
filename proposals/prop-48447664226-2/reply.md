```hypothesis
Factorization Machine (FM) with per-column lookup tables captures pairwise feature interactions
critical for tabular data like Adult, while retaining O(d*k) inference speed (d=14 columns, k=8 factors).
It should beat label-linear (0.8524) by modeling categorical interactions (e.g., education×occupation)
at ~2× label-linear's instruction cost. If dev accuracy ≤0.853 or Ir/item >2000, the approach fails.
```
```python
import json, math, os, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_CHOICES = [4, 8, 16]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_enc(X, types):
    """Return list of enc[j] (256 x D_j) and offsets into concat feature space."""
    enc, offsets = [], []
    off = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # 256 x 1
            enc.append(E.astype(np.float32))
            offsets.append((off, off + 1))
            off += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            offsets.append((off, off + len(vals)))
            off += len(vals)
    return enc, offsets, off

def encode_all(X, enc, offsets, D):
    n = X.shape[0]
    Z = np.zeros((n, D), np.float32)
    for j, (E, (a, b)) in enumerate(zip(enc, offsets)):
        Z[:, a:b] = E[X[:, j]]
    return Z

def train_fm(Z, y, C, k, rng):
    n, D = Z.shape
    # params per class: w_c (D), V_c (k, D)
    w = np.zeros((C, D), np.float32)
    V = (rng.uniform(-1, 1, (C, k, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)
            # forward
            lin = z @ w.T  # bsz x C
            inter = np.zeros((bsz, C), np.float32)
            for c in range(C):
                for f in range(k):
                    vz = z @ V[c, f]  # bsz
                    v2z2 = (z * z) @ (V[c, f] * V[c, f])
                    inter[:, c] += 0.5 * (vz * vz - v2z2)
            logit = lin + inter
            # softmax
            logit -= logit.max(axis=1, keepdims=True)
            exp = np.exp(logit)
            P = exp / exp.sum(axis=1, keepdims=True)
            P[np.arange(bsz), yy] -= 1.0
            g = (P / bsz).astype(np.float32)  # bsz x C
            # gradients
            gw = z.T @ g + L2 * w  # D x C
            gV = np.zeros_like(V)
            for c in range(C):
                gc = g[:, c:c+1]  # bsz x 1
                for f in range(k):
                    vz = z @ V[c, f]  # bsz
                    # d inter / d V = (vz * z - V * z^2) * g
                    gV[c, f] = (z.T @ (gc * vz[:, None]) - V[c, f] * (z * z).sum(axis=0)) / bsz + L2 * V[c, f]
            # Adam update
            t += 1
            for p, m, v, gr in [(w, mw, vw, gw.T), (V, mV, vV, gV)]:
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return w, V

def eval_fm(Z, y, w, V, C, k):
    n = Z.shape[0]
    lin = Z @ w.T
    inter = np.zeros((n, C), np.float32)
    for c in range(C):
        for f in range(k):
            vz = Z @ V[c, f]
            v2z2 = (Z * Z) @ (V[c, f] * V[c, f])
            inter[:, c] += 0.5 * (vz * vz - v2z2)
    logit = lin + inter
    pred = logit.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = int(0.8 * n)

    # Tuning on last 20%
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    enc_tr, offsets, D = build_enc(X_tr, types)
    Z_tr = encode_all(X_tr, enc_tr, offsets, D)
    Z_va = encode_all(X_va, enc_tr, offsets, D)  # use train encoding for valid

    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        w, V = train_fm(Z_tr, y_tr, C, k, np.random.default_rng(SEED))
        acc = eval_fm(Z_va, y_va, w, V, C, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on all data with best_k
    enc, offsets, D = build_enc(X, types)
    Z = encode_all(X, enc, offsets, D)
    w, V = train_fm(Z, y, C, best_k, np.random.default_rng(SEED))

    # Build lookup tables: lin[j][b][c], fac[j][b][c][f]
    lin = np.zeros((d, 256, C), np.float32)
    fac = np.zeros((d, 256, C, best_k), np.float32)
    for j, (E, (a, b)) in enumerate(zip(enc, offsets)):
        w_slice = w[:, a:b]  # C x D_j
        V_slice = V[:, :, a:b]  # C x k x D_j
        for byte_val in range(256):
            e = E[byte_val]  # D_j
            for c in range(C):
                lin[j, byte_val, c] = np.dot(w_slice[c], e)
                for f in range(best_k):
                    fac[j, byte_val, c, f] = np.dot(V_slice[c, f], e)

    # Save weights.bin
    magic = 0x464D0001  # 'FM' + version 1
    hdr = struct.pack("<4i", magic, d, C, best_k)
    out = hdr + lin.astype("<f4").tobytes() + fac.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], k = (int)hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 16) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * C * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *fac = lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *xi = next_rec(x, nx, &pos, &reclen);
        if (reclen != (uint32_t)d) { fprintf(stderr, "item %ld len %u != %d\n", i, reclen, d); return 3; }

        float logit[2] = {0.0f, 0.0f};
        for (int c = 0; c < 2; c++) {
            float lsum = 0.0f;
            for (int j = 0; j < d; j++) {
                lsum += lin[((long)j * 256 + xi[j]) * C + c];
            }
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float sum = 0.0f, sum_sq = 0.0f;
                const float *fac_cf = fac + ((long)c * k + f) * d * 256;
                for (int j = 0; j < d; j++) {
                    float v = fac_cf[(long)j * 256 + xi[j]];
                    sum += v;
                    sum_sq += v * v;
                }
                inter += 0.5f * (sum * sum - sum_sq);
            }
            logit[c] = lsum + inter;
        }
        out_byte = (logit[1] > logit[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```