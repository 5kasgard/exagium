```hypothesis
We propose a "shared-embedding MLP" family. The 16 input bytes are characters from a small alphabet; sharing a single embedding table across all positions captures character-level similarities and drastically reduces parameters compared to position-specific one-hot encodings. A hidden ReLU layer adds non-linear interactions between positions. This should beat label-linear (0.3375) on dev accuracy while keeping inference fast (small dense matrices). If dev accuracy does not exceed 0.3375 or inference cost exceeds label-linear significantly, the hypothesis fails.
```

```python
"""Shared-embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: shared byte embedding (256 x d), position-specific linear (d x H) per position,
sum -> ReLU -> output linear (H x C). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x4D4F444C, int32 d,H,C,npos; float32 embedding[256*d], Wh[npos*d*H], bh[H], Wout[H*C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
H = 128         # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x4D4F444C  # "MODEL" in little-endian ASCII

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
    n, npos = X.shape
    C = card["classes"]
    assert npos == 16

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embedding: 256 x D
    scale = math.sqrt(6.0 / (256 + D))
    E = (rng.uniform(-1, 1, (256, D)) * scale).astype(np.float32)
    # Wh: npos x D x H
    scale = math.sqrt(6.0 / (D + H))
    Wh = (rng.uniform(-1, 1, (npos, D, H)) * scale).astype(np.float32)
    bh = np.zeros(H, np.float32)
    # Wout: H x C
    scale = math.sqrt(6.0 / (H + C))
    Wout = (rng.uniform(-1, 1, (H, C)) * scale).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [E, Wh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, npos)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # embeddings: (B, npos, D)
            emb = E[xb]
            # hidden pre-activation: sum over positions of emb[:,j] @ Wh[j]
            hidden = np.zeros((B, H), np.float32)
            for j in range(npos):
                hidden += emb[:, j] @ Wh[j]
            hidden += bh
            # ReLU
            hidden_relu = np.maximum(hidden, 0)
            # Output
            logits = hidden_relu @ Wout + bout  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B  # (B, C)

            # Backprop
            dWout = hidden_relu.T @ dlogits + L2 * Wout
            dbout = dlogits.sum(axis=0)
            dhidden_relu = dlogits @ Wout.T  # (B, H)
            dhidden = dhidden_relu * (hidden > 0)

            dbh = dhidden.sum(axis=0)
            dWh = np.zeros_like(Wh)
            dE = np.zeros_like(E)
            for j in range(npos):
                # dWh[j] = emb[:,j].T @ dhidden + L2 * Wh[j]
                dWh[j] = emb[:, j].T @ dhidden + L2 * Wh[j]
                # dE for this position
                dE_j = dhidden @ Wh[j].T  # (B, D)
                np.add.at(dE, xb[:, j], dE_j)

            grads = [dE, dWh, dbh, dWout, dbout]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    header = struct.pack("<5i", MAGIC, D, H, C, npos)
    out = bytearray()
    out += header
    out += E.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Shared-embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4D4F444C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], npos = hd[4];
    if (npos != 16) { fprintf(stderr, "expected 16 positions\n"); return 3; }
    long expected = 20L + 4L * (256L * D + (long)npos * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *Wh = E + 256 * D;
    const float *bh = Wh + (long)npos * D * H;
    const float *Wout = bh + H;
    const float *bout = Wout + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    if (!hidden || !logits) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)npos) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, npos); return 3; }

        // hidden = bh
        memcpy(hidden, bh, H * sizeof(float));
        // accumulate position contributions
        for (int j = 0; j < npos; j++) {
            const float *e = E + xi[j] * D;
            const float *w = Wh + (long)j * D * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int d = 0; d < D; d++) sum += e[d] * w[(long)d * H + h];
                hidden[h] += sum;
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * Wout[(long)h * C + c];
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```