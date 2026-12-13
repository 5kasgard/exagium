```hypothesis
A two-hidden-layer MLP (32, 16 ReLU units) with per-pixel lookup tables will exceed label-linear (0.9613) and label-mlp16 (0.9770) on dev accuracy by capturing higher-order pixel interactions, while inference stays ~2× label-linear cost (~10k Ir/item). If dev accuracy ≤ 0.9770, the extra depth adds no value for this small dataset.
```

```python
"""Two-hidden-layer table family (H1=32, H2=16) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Grid-searches H1,H2,LR,L2 on last 20% of train.in,
then retrains on all train. Exports magic 0x54424C33, d, H1, H2, C; float32 T[d][256][H1],
b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES, MAX_EPOCHS, BATCH = 600000, 100, 64
GRID = {
    "H1": [32, 48],
    "H2": [16, 24],
    "LR": [1e-3, 3e-3],
    "L2": [1e-4, 3e-4],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(card, Xtr):
    """Fit per-byte encoders on Xtr, return list of (256, dj) float64 tables and total k."""
    enc, k = [], 0
    for j, t in enumerate(card["input"]["types"]):
        v = Xtr[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]
            enc.append(E)
            k += 1
        else:
            vals = np.unique(Xtr[:, j])
            E = np.zeros((256, len(vals)), np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            k += len(vals)
    return enc, k


def apply_enc(enc, X):
    """Apply encoders to X (n, d) -> Z (n, k) float32."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_mlp(Z, y, H1, H2, C, LR, L2, rng, epochs, batch):
    n, k = Z.shape
    # init
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            g3 = softmax_grad(logits, yy)
            # backward
            grads = [None] * 6
            grads[5] = g3.sum(0)                       # b3
            grads[4] = h2.T @ g3 + L2 * W3             # W3
            g2 = (g3 @ W3.T) * (a2 > 0)
            grads[3] = g2.sum(0)                       # b2
            grads[2] = h1.T @ g2 + L2 * W2             # W2
            g1 = (g2 @ W2.T) * (a1 > 0)
            grads[1] = g1.sum(0)                       # b1
            grads[0] = z.T @ g1 + L2 * W1              # W1
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def accuracy(Z, y, params):
    W1, b1, W2, b2, W3, b3 = params
    a1 = Z @ W1 + b1
    h1 = np.maximum(a1, 0)
    a2 = h1 @ W2 + b2
    h2 = np.maximum(a2, 0)
    logits = h2 @ W3 + b3
    pred = logits.argmax(1)
    return (pred == y).mean()


def export_weights(card, enc, params, d, H1, H2, C):
    W1, b1, W2, b2, W3, b3 = params
    # Build per-byte tables T[d][256][H1]
    off = 0
    T_list = []
    for E in enc:
        dj = E.shape[1]
        Tj = (E @ W1[off:off + dj]).astype(np.float32)
        T_list.append(Tj)
        off += dj
    T = np.stack(T_list)  # (d, 256, H1)
    out = struct.pack("<5i", 0x54424C33, d, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    return out


def expected_size(d, H1, H2, C):
    return 20 + 4 * (d * 256 * H1 + H1 + H1 * H2 + H2 + H2 * C + C)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(y)
    tune_n = n // 5  # last 20%
    idx = np.arange(n)
    tr_idx, tu_idx = idx[:-tune_n], idx[-tune_n:]

    # Fit encoders on training split for grid search
    enc_tr, k = encode(card, X[tr_idx])
    Z_tr = apply_enc(enc_tr, X[tr_idx])
    Z_tu = apply_enc(enc_tr, X[tu_idx])
    y_tr, y_tu = y[tr_idx], y[tu_idx]

    best_acc, best_cfg, best_params = -1, None, None
    for H1 in GRID["H1"]:
        for H2 in GRID["H2"]:
            for LR in GRID["LR"]:
                for L2 in GRID["L2"]:
                    rng = np.random.default_rng(SEED)
                    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(tr_idx)))
                    params = train_mlp(Z_tr, y_tr, H1, H2, C, LR, L2, rng, epochs, BATCH)
                    acc = accuracy(Z_tu, y_tu, params)
                    if acc > best_acc:
                        best_acc, best_cfg, best_params = acc, (H1, H2, LR, L2), params
    print(f"best tuning acc={best_acc:.4f} cfg={best_cfg}", file=sys.stderr)

    # Retrain on full train with best config
    H1, H2, LR, L2 = best_cfg
    enc_full, k = encode(card, X)
    Z_full = apply_enc(enc_full, X)
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params = train_mlp(Z_full, y, H1, H2, C, LR, L2, rng, epochs, BATCH)

    # Export
    out = export_weights(card, enc_full, params, d, H1, H2, C)
    if len(out) != expected_size(d, H1, H2, C):
        raise RuntimeError("weights size mismatch")
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer table family (H1, H2 ReLU) for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class index (argmax, first max wins).
 * Weight format: magic 0x54424C33, int32 d, H1, H2, C; float32 T[d][256][H1], b1[H1],
 *   W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54424C33) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *a1 = malloc(sizeof(float) * H1);
    float *a2 = malloc(sizeof(float) * H2);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H1; u++) a1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) a1[u] += t[u];
        }
        for (int v = 0; v < H2; v++) a2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float h = a1[u] > 0.0f ? a1[u] : 0.0f;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) a2[v] += h * w[v];
        }
        for (int c = 0; c < C; c++) sc[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float h = a2[v] > 0.0f ? a2[v] : 0.0f;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) sc[c] += h * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```