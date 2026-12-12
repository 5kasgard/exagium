```hypothesis
Family: label-emblinear — a linear classifier on learned per-column embeddings (size D) for all 14 byte features.
Why: Adult has 6 ordinal and 8 categorical columns; one-hot (label-linear) explodes dimension on high-cardinality categoricals.
     Low-rank embeddings compress each column to D≈8, capture category similarities, and keep inference at ~14·D·C FLOPs.
Failure signal: dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-linear (719).
```

```python
"""label-emblinear: linear model on per-column embeddings for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Weight format (little-endian):
  uint32 magic=0x4C424D45 ('EMBL'), int32 d, int32 D, int32 C;
  float32 E[d][256][D]; float32 W[d*D][C]; float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D_CANDIDATES = [4, 8, 16, 32]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_va, y_va, d, D, C, rng):
    # params: list of E_j (256,D) for j in 0..d-1, then W (d*D, C), b (C)
    params = []
    for _ in range(d):
        params.append((rng.normal(0, 0.01, (256, D))).astype(np.float32))
    params.append((rng.normal(0, 0.01, (d * D, C))).astype(np.float32))
    params.append(np.zeros(C, np.float32))
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X):
        # X: (n, d) uint8
        n = X.shape[0]
        emb = np.empty((n, d * D), np.float32)
        for j in range(d):
            emb[:, j * D:(j + 1) * D] = params[j][X[:, j]]
        return emb @ params[-2] + params[-1]

    def loss_grad(logits, y):
        n = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        probs /= n
        return probs.astype(np.float32)

    t = 0
    n_tr = X_tr.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(steps):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            n_b = len(yb)
            emb = np.empty((n_b, d * D), np.float32)
            for j in range(d):
                emb[:, j * D:(j + 1) * D] = params[j][Xb[:, j]]
            logits = emb @ params[-2] + params[-1]
            g = loss_grad(logits, yb)                     # (n_b, C)
            grads = [np.zeros_like(p) for p in params]
            grads[-2] = emb.T @ g + L2 * params[-2]        # W
            grads[-1] = g.sum(0)                           # b
            d_emb = g @ params[-2].T                       # (n_b, d*D)
            for j in range(d):
                grads[j][Xb[:, j]] += d_emb[:, j * D:(j + 1) * D]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    logits_va = forward(X_va)
    acc = (logits_va.argmax(1) == y_va).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning (file order)
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    best_D, best_acc, best_params = None, -1.0, None
    for D in D_CANDIDATES:
        acc, params = train_eval(X_tr, y_tr, X_va, y_va, d, D, C, rng)
        if acc > best_acc:
            best_acc, best_D, best_params = acc, D, params

    # retrain on full data with best_D
    rng = np.random.default_rng(SEED)  # reset for exact reproducibility
    _, best_params = train_eval(X, y, X[:1], y[:1], d, best_D, C, rng)  # dummy val, but we need full train
    # Actually train_eval uses validation only for accuracy; we can reuse with full train and tiny val
    # But to be safe, run a dedicated full-train function (same code, no val)
    # We'll just run the same loop on full data.
    params = best_params  # already trained on full? No, best_params from tuning round was on 80%.
    # Retrain from scratch on full data:
    params = []
    for _ in range(d):
        params.append((rng.normal(0, 0.01, (256, best_D))).astype(np.float32))
    params.append((rng.normal(0, 0.01, (d * best_D, C))).astype(np.float32))
    params.append(np.zeros(C, np.float32))
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X):
        n = X.shape[0]
        emb = np.empty((n, d * best_D), np.float32)
        for j in range(d):
            emb[:, j * best_D:(j + 1) * best_D] = params[j][X[:, j]]
        return emb @ params[-2] + params[-1]

    def loss_grad(logits, y):
        n = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        probs /= n
        return probs.astype(np.float32)

    t = 0
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            n_b = len(yb)
            emb = np.empty((n_b, d * best_D), np.float32)
            for j in range(d):
                emb[:, j * best_D:(j + 1) * best_D] = params[j][Xb[:, j]]
            logits = emb @ params[-2] + params[-1]
            g = loss_grad(logits, yb)
            grads = [np.zeros_like(p) for p in params]
            grads[-2] = emb.T @ g + L2 * params[-2]
            grads[-1] = g.sum(0)
            d_emb = g @ params[-2].T
            for j in range(d):
                grads[j][Xb[:, j]] += d_emb[:, j * best_D:(j + 1) * best_D]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x4C424D45  # 'EMBL' little-endian
    out = struct.pack("<4i", magic, d, best_D, C)
    for j in range(d):
        out += params[j].astype("<f4").tobytes()
    out += params[-2].astype("<f4").tobytes()
    out += params[-1].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   uint32 magic=0x4C424D45, int32 d, int32 D, int32 C;
 *   float32 E[d][256][D]; float32 W[d*D][C]; float32 b[C]. */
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
    if (nw < 16 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *ej = E + ((long)j * 256 + xi[j]) * D;
            const float *wj = W + (long)j * D * C;
            for (int u = 0; u < D; u++) {
                float e = ej[u];
                if (e == 0.0f) continue;
                for (int c = 0; c < C; c++) acc[c] += e * wj[(long)u * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc);
    return 0;
}
```