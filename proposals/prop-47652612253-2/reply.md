```hypothesis
Family: label-emb (embedding summation + linear). Treat each of the 14 bytes as a categorical token (0-255), learn a
small embedding per feature-value (d=14, D=8), sum them, then a linear layer to 2 classes. This captures feature
interactions via the shared embedding space while staying extremely fast: 14 table lookups + 8*14 FMA + 2*8 FMA.
It should beat label-linear (0.8524) because ordinal quantization loses order information; embeddings recover it.
Failure: dev accuracy ≤ 0.853 or Ir/item ≥ 700.
```

```python
"""label-emb: embedding summation + linear classifier for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x454D4231, d, D, C; embeddings[d][256][D] (f32); W[D][C] (f32); b[C] (f32)."""
import json, math, struct, sys

import numpy as np

D = 8                 # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2        # last 20% for early stopping / LR tuning (not used in final training)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # split for validation (last 20%)
    val_split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:val_split], y[:val_split]
    X_val, y_val = X[val_split:], y[val_split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)
    # embeddings: (d, 256, D)
    emb = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))
    W = (rng.normal(0, 0.01, (D, C)).astype(np.float32))
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8 -> sum embeddings -> (B, D)
        B = Xb.shape[0]
        # gather embeddings for each feature
        # vectorized: for each feature j, take emb[j, Xb[:, j], :] -> (B, D)
        summed = np.zeros((B, D), dtype=np.float32)
        for j in range(d):
            summed += emb[j, Xb[:, j], :]
        logits = summed @ W + b  # (B, C)
        return summed, logits

    def loss_grad(summed, logits, yb):
        B = logits.shape[0]
        # softmax
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # cross-entropy gradient
        grad_logits = probs.copy()
        grad_logits[np.arange(B), yb] -= 1.0
        grad_logits /= B
        # gradients
        grad_W = summed.T @ grad_logits + L2 * W
        grad_b = grad_logits.sum(axis=0)
        grad_summed = grad_logits @ W.T  # (B, D)
        # embedding gradients: scatter add
        grad_emb = np.zeros_like(emb)
        for j in range(d):
            # for each sample, add grad_summed[i] to emb[j, Xb[i, j]]
            np.add.at(grad_emb[j], Xb[:, j], grad_summed)
        grad_emb += L2 * emb
        return grad_emb, grad_W, grad_b

    def adam_step(param, grad, m, v):
        nonlocal t
        m *= beta1; m += (1 - beta1) * grad
        v *= beta2; v += (1 - beta2) * (grad * grad)
        m_hat = m / (1 - beta1 ** (t + 1))
        v_hat = v / (1 - beta2 ** (t + 1))
        param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            summed, logits = forward(Xb)
            grad_emb, grad_W, grad_b = loss_grad(summed, logits, yb)
            t += 1
            adam_step(emb, grad_emb, m_emb, v_emb)
            adam_step(W, grad_W, m_W, v_W)
            adam_step(b, grad_b, m_b, v_b)

        # validation accuracy
        summed_val, logits_val = forward(X_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (emb.copy(), W.copy(), b.copy())

    # retrain on full data with best params as initialization (or just use best_params)
    emb, W, b = best_params
    # one more pass on full data to polish
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        Xb, yb = X[idx], y[idx]
        summed, logits = forward(Xb)
        grad_emb, grad_W, grad_b = loss_grad(summed, logits, yb)
        t += 1
        adam_step(emb, grad_emb, m_emb, v_emb)
        adam_step(W, grad_W, m_W, v_W)
        adam_step(b, grad_b, m_b, v_b)

    # write weights
    # magic, d, D, C
    out = struct.pack("<4i", 0x454D4231, d, D, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index.
 * Weights: magic 0x454D4231, int32 d, D, C; float emb[d][256][D], W[D][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = (float *)calloc(D, sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(summed, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) summed[u] += e[u];
        }
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int u = 0; u < D; u++) acc += summed[u] * W[(long)u * C + c];
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```