```hypothesis
We propose "label-embed": a shallow network with learned token and positional embeddings summed and fed to a linear classifier. This captures character similarities and positional effects with far fewer parameters than label-linear (~10k vs 266k floats), reducing memory and compute. It should exceed label-linear's 33.75% dev accuracy because embeddings generalize across similar characters (e.g., letters). If dev accuracy is ≤33.75% or latency exceeds label-linear, the hypothesis fails.
```

```python
"""label-embed: token + positional embeddings summed -> linear classifier.
train.py: deterministic, single-threaded, stdlib + numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights: magic 0x454D4244, int32 d, D, C; float32 token_emb[256*D], pos_emb[d*D], W[D*C], b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (after tuning on the tuning split)
D = 32
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_epoch(X, y, token_emb, pos_emb, W, b, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        # Forward
        h = np.zeros((len(xb), D), dtype=np.float32)
        for j in range(xb.shape[1]):
            h += token_emb[xb[:, j]] + pos_emb[j]
        logits = h @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Loss gradient
        grad_logits = probs
        grad_logits[np.arange(len(yb)), yb] -= 1.0
        grad_logits /= len(yb)
        # Backprop
        grad_W = h.T @ grad_logits + L2 * W
        grad_b = grad_logits.sum(axis=0)
        grad_h = grad_logits @ W.T
        grad_token = np.zeros_like(token_emb)
        grad_pos = np.zeros_like(pos_emb)
        for j in range(xb.shape[1]):
            np.add.at(grad_token, xb[:, j], grad_h)
            grad_pos[j] += grad_h.sum(axis=0)
        grad_token += L2 * token_emb
        grad_pos += L2 * pos_emb
        # Adam update (simplified: no bias correction, fixed beta)
        beta1, beta2 = 0.9, 0.999
        for param, grad, m, v in zip(
            [token_emb, pos_emb, W, b],
            [grad_token, grad_pos, grad_W, grad_b],
            [m_token, m_pos, m_W, m_b],
            [v_token, v_pos, v_W, v_b]
        ):
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * grad * grad
            param -= LR * m / (np.sqrt(v) + 1e-8)

def evaluate(X, y, token_emb, pos_emb, W, b):
    h = np.zeros((X.shape[0], D), dtype=np.float32)
    for j in range(X.shape[1]):
        h += token_emb[X[:, j]] + pos_emb[j]
    logits = h @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on tuning split
    best_acc = -1.0
    best_params = None
    for D_cand in [16, 32, 64]:
        for LR_cand in [0.003, 0.01, 0.03]:
            rng = np.random.default_rng(SEED)
            token_emb = (rng.normal(0, 0.01, (256, D_cand))).astype(np.float32)
            pos_emb = (rng.normal(0, 0.01, (d, D_cand))).astype(np.float32)
            W = (rng.normal(0, 0.01, (D_cand, C))).astype(np.float32)
            b = np.zeros(C, dtype=np.float32)
            m_token = np.zeros_like(token_emb); v_token = np.zeros_like(token_emb)
            m_pos = np.zeros_like(pos_emb); v_pos = np.zeros_like(pos_emb)
            m_W = np.zeros_like(W); v_W = np.zeros_like(W)
            m_b = np.zeros_like(b); v_b = np.zeros_like(b)
            for _ in range(EPOCHS):
                train_epoch(X_train, y_train, token_emb, pos_emb, W, b, rng)
            acc = evaluate(X_val, y_val, token_emb, pos_emb, W, b)
            if acc > best_acc:
                best_acc = acc
                best_params = (D_cand, LR_cand, token_emb.copy(), pos_emb.copy(), W.copy(), b.copy())

    D_best, LR_best, token_emb, pos_emb, W, b = best_params
    # Retrain on full data
    rng = np.random.default_rng(SEED)
    m_token = np.zeros_like(token_emb); v_token = np.zeros_like(token_emb)
    m_pos = np.zeros_like(pos_emb); v_pos = np.zeros_like(pos_emb)
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_b = np.zeros_like(b); v_b = np.zeros_like(b)
    for _ in range(EPOCHS):
        train_epoch(X, y, token_emb, pos_emb, W, b, rng)

    # Export weights
    out = struct.pack("<4i", 0x454D4244, d, D_best, C)
    out += token_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + 4L * (256L * D + (long)d * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *token_emb = (const float *)(hd + 4);
    const float *pos_emb = token_emb + 256L * D;
    const float *W = pos_emb + (long)d * D;
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *te = token_emb + (long)xi[j] * D;
            const float *pe = pos_emb + (long)j * D;
            for (int k = 0; k < D; k++) h[k] += te[k] + pe[k];
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int k = 0; k < D; k++) s += h[k] * W[(long)k * C + c];
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```