```hypothesis
Propose label-embnn: per-feature embeddings (all 14 columns treated as categorical) feeding a single ReLU hidden layer. This captures non-linear feature interactions more effectively than label-linear's one-hot+z-score while keeping inference fast (embedding lookup + small dense layers). Expect dev accuracy >0.859 (beating label-mlp16) with ~2x label-linear's CPU cost. Failure if dev accuracy ≤0.8524 or instructions/item >1500.
```
```python
"""label-embnn: embedding + 1-hidden-layer MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes all 14 features as categorical (0-255) with learned embeddings.
Grid-searches (E,H,lr,L2) on last 20% of train.in, then trains on all train.
Weights format: magic 0x454D424E, d, E, H, C; float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100
BATCH = 64

# grid to search on tuning split
GRID = [
    {"E": 4, "H": 16, "lr": 1e-3, "L2": 1e-4},
    {"E": 4, "H": 32, "lr": 1e-3, "L2": 1e-4},
    {"E": 8, "H": 16, "lr": 1e-3, "L2": 1e-4},
    {"E": 8, "H": 32, "lr": 1e-3, "L2": 1e-4},
    {"E": 8, "H": 64, "lr": 3e-3, "L2": 1e-4},
    {"E": 16, "H": 32, "lr": 1e-3, "L2": 1e-5},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_eval(X_tr, y_tr, X_val, y_val, d, C, E, H, lr, L2, epochs, rng):
    # parameters
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_tr = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            e = emb[:, xb.T, :].transpose(1, 0, 2).reshape(len(yb), d * E)  # (B, d*E)
            h = np.maximum(e @ W1 + b1, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g = (probs / len(yb)).astype(np.float32)
            # backward
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T * (h > 0)
            gW1 = e.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            # emb gradient: (d, B, E) from gh reshaped
            gh_emb = gh.reshape(len(yb), d, E)
            gemb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gemb[j], vals, gh_emb[:, j, :])
            gemb += L2 * emb
            grads = [gemb, gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    e_val = emb[:, X_val.T, :].transpose(1, 0, 2).reshape(len(y_val), d * E)
    h_val = np.maximum(e_val @ W1 + b1, 0)
    logits_val = h_val @ W2 + b2
    pred = logits_val.argmax(axis=1)
    acc = (pred == y_val).mean()
    return params, acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    # grid search
    best_acc, best_params, best_cfg = -1, None, None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    for cfg in GRID:
        params, acc = train_eval(X_tr, y_tr, X_val, y_val, d, C, cfg["E"], cfg["H"], cfg["lr"], cfg["L2"], epochs, rng)
        if acc > best_acc:
            best_acc, best_params, best_cfg = acc, params, cfg
    # retrain on full data with best config
    rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params, _ = train_eval(X, y, X[:1], y[:1], d, C, best_cfg["E"], best_cfg["H"], best_cfg["lr"], best_cfg["L2"], epochs_full, rng)
    emb, W1, b1, W2, b2 = final_params
    # write weights
    magic = 0x454D424E  # 'EMBN'
    out = struct.pack("<5i", magic, d, best_cfg["E"], best_cfg["H"], C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (each 0-255). Output: 1 byte class index.
 * Weights format: int32 magic(0x454D424E), d, E, H, C;
 * float32 emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1 || E < 1 || H < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = concat + (long)j * E;
            memcpy(dst, src, sizeof(float) * E);
        }
        // hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int w = 0; w < d * E; w++) sum += concat[w] * W1[(long)w * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```