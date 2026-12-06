```hypothesis
Factorization Machine (label-fm) adds pairwise feature interactions via low-rank embeddings (k=8) on top of a linear model. The Adult dataset has strong feature interactions (e.g., education×occupation, age×hours-per-week) that linear models miss. Training uses Adam on cross-entropy with L2, tuned on the last 20% of train.in for k∈{4,8}, lr∈{1e-3,3e-3}, l2∈{1e-4,1e-3}. Inference computes the FM term in O(d·k) per item. If dev accuracy ≤0.8524 (label-linear) or inference cost >2× label-linear, the model does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via k-dim embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Tunes k, lr, l2 on last 20% of train.in, then trains on all.
Weights format: magic 0x464D5F31, int32 d, k, C; float32 emb[d*256*k], lin[d*256*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100
BATCH = 64
TUNE_FRAC = 0.2

GRID = {
    'k': [4, 8],
    'lr': [1e-3, 3e-3],
    'l2': [1e-4, 1e-3],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode(card, X):
    """Return list of (feature_index, value) per sample, and d."""
    d = card["input"]["bytes"]
    return X, d

def init_params(d, k, C, rng):
    emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    lin = np.zeros((d, 256, C), np.float32)
    bias = np.zeros(C, np.float32)
    return emb, lin, bias

def forward(emb, lin, bias, X_idx, k, C):
    """X_idx: (n, d) uint8. Returns logits (n, C), s (n, k), fm_term (n,)."""
    n, d = X_idx.shape
    s = np.zeros((n, k), np.float32)
    s2 = np.zeros((n, k), np.float32)
    logits = np.broadcast_to(bias, (n, C)).copy()
    for j in range(d):
        v = X_idx[:, j]
        e = emb[j, v]          # (n, k)
        s += e
        s2 += e * e
        logits += lin[j, v]    # (n, C)
    fm = 0.5 * np.sum(s * s - s2, axis=1)  # (n,)
    logits += fm[:, None]
    return logits, s, fm

def loss_grad(logits, y):
    n = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_log)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    loss = -np.log(np.maximum(1e-12, exp[np.arange(n), y] / exp.sum(axis=1)))  # not used, for monitoring
    return probs.astype(np.float32)

def train_once(emb, lin, bias, X_tr, y_tr, X_va, y_va, k, C, lr, l2, epochs, rng):
    n, d = X_tr.shape
    params = [emb, lin, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_va = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, s_vals, fm = forward(emb, lin, bias, xb, k, C)
            g = loss_grad(logits, yb)  # (B, C)
            # gradients
            g_emb = np.zeros_like(emb)
            g_lin = np.zeros_like(lin)
            g_bias = g.sum(axis=0)
            # dL/dFM = sum_c g_c
            g_fm = g.sum(axis=1)  # (B,)
            # dL/ds_f = g_fm * s_f
            g_s = g_fm[:, None] * s_vals  # (B, k)
            # dL/de_{j,v,f} = g_fm * (s_f - e_{j,v,f}) for active (j,v)
            for j in range(d):
                v = xb[:, j]
                e = emb[j, v]  # (B, k)
                g_e = g_fm[:, None] * (s_vals - e)  # (B, k)
                np.add.at(g_emb[j], v, g_e)
                np.add.at(g_lin[j], v, g)
            # L2
            g_emb += 2 * l2 * emb
            g_lin += 2 * l2 * lin
            g_bias += 2 * l2 * bias
            grads = [g_emb, g_lin, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        va_logits, _, _ = forward(emb, lin, bias, X_va, k, C)
        va_pred = va_logits.argmax(axis=1)
        va_acc = (va_pred == y_va).mean()
        if va_acc > best_va:
            best_va = va_acc
            best_params = [p.copy() for p in params]
    return best_params, best_va

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(y_all)
    split = int(n * (1 - TUNE_FRAC))
    X_tr, X_va = X_all[:split], X_all[split:]
    y_tr, y_va = y_all[:split], y_all[split:]
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_tr)))
    best_cfg = None
    best_va = -1
    best_params = None
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                emb, lin, bias = init_params(d, k, C, rng)
                params, va = train_once(emb, lin, bias, X_tr, y_tr, X_va, y_va, k, C, lr, l2, epochs, rng)
                if va > best_va:
                    best_va = va
                    best_cfg = (k, lr, l2)
                    best_params = params
    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val_acc={best_va:.4f}", file=sys.stderr)
    # Retrain on all data with best config
    k, lr, l2 = best_cfg
    emb, lin, bias = init_params(d, k, C, rng)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params, _ = train_once(emb, lin, bias, X_all, y_all, X_all[:1], y_all[:1], k, C, lr, l2, epochs_full, rng)
    emb, lin, bias = params
    # Pack weights: magic, d, k, C; emb[d*256*k], lin[d*256*C], bias[C]
    magic = 0x464D5F31  # 'FM_1'
    out = struct.pack("<4i", magic, d, k, C)
    out += emb.astype("<f4").tobytes()
    out += lin.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax).
 * Weights: magic 0x464D5F31, int32 d, k, C; float emb[d*256*k], lin[d*256*C], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d <= 0 || k <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long emb_sz = (long)d * 256 * k;
    long lin_sz = (long)d * 256 * C;
    long bias_sz = C;
    long expected = 16 + 4L * (emb_sz + lin_sz + bias_sz);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, exp %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *lin = emb + emb_sz;
    const float *bias = lin + lin_sz;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * k);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        memset(s, 0, sizeof(float) * k);
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = emb + ((long)j * 256 + v) * k;
            const float *l = lin + ((long)j * 256 + v) * C;
            for (int f = 0; f < k; f++) s[f] += e[f];
            for (int c = 0; c < C; c++) logits[c] += l[c];
        }
        float fm = 0.0f, s2 = 0.0f;
        for (int f = 0; f < k; f++) { fm += s[f] * s[f]; s2 += s[f] * s[f]; }
        fm = 0.5f * (fm - s2);
        for (int c = 0; c < C; c++) logits[c] += fm;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(s); free(logits);
    return 0;
}
```