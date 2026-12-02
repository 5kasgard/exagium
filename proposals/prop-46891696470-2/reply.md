```hypothesis
Family: label-emb (embedding-based logistic regression). Each of the 14 byte features gets a learned D-dimensional embedding (D=8 default, tuned on last 20% of train). Concatenated embeddings feed a linear classifier. This reduces dimensionality vs one-hot, captures value similarities, and stays fast at inference (14 lookups + small matvec). Should beat label-linear (0.8524) by learning distributed representations; if dev accuracy ≤ 0.8524 the approach fails.
```

```python
"""label-emb: embedding-based logistic regression for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameter D (embedding dim) chosen on last 20% of train.in (file order), then retrained on all train.
Exported weights: magic 0x454D424C, d, D, C; float32 emb[d][256][D], W[(d*D)][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D_CANDIDATES = [4, 8, 16]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X_tr, y_tr, X_te, y_te, d, D, C, rng):
    # embeddings: (d, 256, D)
    emb = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    W = np.zeros((d * D, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_tr.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            # embeddings sum: (batch, d*D)
            flat_emb = emb.reshape(d * 256, D)
            xb_flat = xb.reshape(-1) + np.repeat(np.arange(d) * 256, BATCH)
            x_emb = flat_emb[xb_flat].reshape(BATCH, d * D)
            logits = x_emb @ W + b
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # gradients
            grad_W = x_emb.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(0)
            # grad_emb: scatter add
            grad_emb_flat = np.zeros_like(flat_emb)
            g_emb = grad_logits @ W.T  # (BATCH, d*D)
            g_emb_flat = g_emb.reshape(-1)
            np.add.at(grad_emb_flat, xb_flat, g_emb_flat)
            grad_emb = grad_emb_flat.reshape(d, 256, D) + L2 * emb
            grads = [grad_emb, grad_W, grad_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # eval
    flat_emb = emb.reshape(d * 256, D)
    xte_flat = X_te.reshape(-1) + np.repeat(np.arange(d) * 256, X_te.shape[0])
    xte_emb = flat_emb[xte_flat].reshape(X_te.shape[0], d * D)
    logits = xte_emb @ W + b
    preds = logits.argmax(1)
    return (preds == y_te).mean(), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_D, best_params = -1, D_CANDIDATES[0], None
    for D in D_CANDIDATES:
        rng_i = np.random.default_rng(SEED + D)  # independent seed per D
        acc, params = train_eval(X_tr, y_tr, X_te, y_te, d, D, C, rng_i)
        if acc > best_acc:
            best_acc, best_D, best_params = acc, D, params

    # retrain on full data with best_D
    rng_full = np.random.default_rng(SEED + best_D + 1000)
    _, final_params = train_eval(X, y, X[:1], y[:1], d, best_D, C, rng_full)  # dummy eval, returns trained params
    emb, W, b = final_params

    # write weights
    magic = 0x454D424C  # 'L''B''M''E' little-endian
    out = struct.pack("<4i", magic, d, best_D, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || D < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(d * D, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, d * D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) acc[j * D + u] += e[u];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int k_idx = 0; k_idx < d * D; k_idx++) {
            float a = acc[k_idx];
            if (a != 0.0f) {
                const float *w = W + (long)k_idx * C;
                for (int c = 0; c < C; c++) scores[c] += a * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```