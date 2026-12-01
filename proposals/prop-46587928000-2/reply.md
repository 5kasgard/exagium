```hypothesis
Family: label-embed. Position-specific byte embeddings (8-dim) + linear classifier.
Why: TinyShakespeare has strong local character correlations; embeddings capture byte similarity (e.g., 'e' and 'a' near each other) with far fewer parameters than label-linear's 16*256*65 table. The 16*8=128 dense features feed a single linear layer, keeping inference fast (dense dot product). If dev accuracy ≤ 0.3375 (label-linear) or Ir/item ≥ 7359, the hypothesis fails.
```

```python
"""label-embed: position-specific byte embeddings (dim=8) + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Weights format: magic 0x454D4244, d=16, D=8, C=65;
float32 E[d][256][D], W[(d*D)][C], b[C]."""
import json, math, struct, sys

import numpy as np

D = 8          # embedding dimension per position
SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 256
EPOCHS = 30
VAL_FRAC = 0.2   # last 20% for hyperparameter selection (fixed D here)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    # split for validation (last 20%)
    val_split = int(n * (1 - VAL_FRAC))
    X_tr, X_val = X[:val_split], X[val_split:]
    y_tr, y_val = y[:val_split], y[val_split:]

    rng = np.random.default_rng(SEED)
    # embeddings: (d, 256, D)
    E = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # linear weights: (d*D, C), bias: (C,)
    W = (rng.normal(0, 0.01, (d * D, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [E, W, b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # gather embeddings: (B, d, D)
        emb = E[np.arange(d), Xb.T].transpose(1, 0, 2)  # (B, d, D)
        flat = emb.reshape(B, d * D)                    # (B, d*D)
        logits = flat @ W + b                           # (B, C)
        return logits, flat

    def loss_grad(logits, yb):
        # softmax + cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        probs /= len(yb)
        return probs.astype(np.float32)

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, flat = forward(Xb)
            g = loss_grad(logits, yb)          # (B, C)

            # gradients
            gW = flat.T @ g + L2 * W           # (d*D, C)
            gb = g.sum(axis=0) + L2 * b        # (C,)
            # backprop to embeddings
            g_flat = g @ W.T                   # (B, d*D)
            g_emb = g_flat.reshape(len(Xb), d, D)  # (B, d, D)
            gE = np.zeros_like(E)
            np.add.at(gE, (np.arange(d), Xb.T), g_emb.transpose(1, 0, 2))
            gE += L2 * E

            grads = [gE, gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best params? We'll just use best_params from validation.
    # But the rules: choose settings on tuning split, then train on all of train.
    # Since we only have one setting (D fixed), we can retrain on full data starting from best_params.
    # However, the example doesn't retrain; we'll do a quick retrain on full data for a few epochs.
    E, W, b = best_params
    m = [np.zeros_like(p) for p in best_params]
    v = [np.zeros_like(p) for p in best_params]
    t = 0
    for epoch in range(5):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, flat = forward(Xb)
            g = loss_grad(logits, yb)
            gW = flat.T @ g + L2 * W
            gb = g.sum(axis=0) + L2 * b
            g_flat = g @ W.T
            g_emb = g_flat.reshape(len(Xb), d, D)
            gE = np.zeros_like(E)
            np.add.at(gE, (np.arange(d), Xb.T), g_emb.transpose(1, 0, 2))
            gE += L2 * E
            grads = [gE, gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip([E, W, b], grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights: magic, d, D, C; then E (d*256*D), W (d*D*C), b (C)
    magic = 0x454D4244  # 'EMBD' little-endian
    header = struct.pack("<4i", magic, d, D, C)
    out = header
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D4244, int32 d, D, C; float32 E[d][256][D], W[(d*D)][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || D != 8 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < d * D; f++) sum += emb_concat[f] * W[(long)f * C + c];
            logits[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```