```hypothesis
Propose an embedding-MLP family: learn a small (8-dim) embedding per context byte, concatenate (128-d), one ReLU layer (32 units), then linear to 65 classes. This captures position-specific byte interactions nonlinearly while keeping inference fast via precomputed contribution tables (16*256*32 floats). Expect >0.34 accuracy at ~10k Ir/item; if dev accuracy ≤0.3375 or cost >15k Ir/item, the hypothesis fails.
```

```python
"""Embedding-MLP family for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position byte embeddings (E=8) -> concat (d*E=128) -> ReLU hidden (H=32) -> linear output (C=65).
Exported as precomputed contribution tables for fast inference:
  int32 magic 0x454D4244 ('EMBD'), d, H, C;
  float32 contrib[d][256][H], hid_bias[H], out_w[H][C], out_bias[C].
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension per byte
H = 32         # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # embeddings: (batch, d, E)
        e = emb[Xb]                       # (batch, d, E)
        e = e.reshape(batch, d * E)       # (batch, d*E)
        h_pre = e @ W1 + b1               # (batch, H)
        h = np.maximum(h_pre, 0)
        logits = h @ W2 + b2              # (batch, C)
        return logits, h, e

    def softmax_grad(logits, yb):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yb)), yb] -= 1.0
        return (P / len(yb)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, e = forward(Xb)
            g = softmax_grad(logits, yb)          # (batch, C)

            # grads for output layer
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)

            # backprop through ReLU
            gh = g @ W2.T
            gh[h == 0] = 0

            # grads for hidden layer
            gW1 = e.T @ gh + L2 * W1
            gb1 = gh.sum(0)

            # grads for embeddings: (batch, d, E)
            geh = (gh @ W1.T).reshape(-1, d, E)
            gemb = np.zeros_like(emb)
            np.add.at(gemb, (Xb[:, :, None], np.arange(E)), geh)
            # gemb shape (d, 256, E) accumulated correctly? Let's do it per position:
            # Actually, we can accumulate using a loop over positions for clarity and correctness.
            gemb = np.zeros_like(emb)
            for j in range(d):
                bytes_j = Xb[:, j]
                # geh_j: (batch, E)
                geh_j = geh[:, j, :]
                # accumulate into gemb[j, bytes_j, :]
                np.add.at(gemb[j], bytes_j, geh_j)
            gemb += L2 * emb

            grads = [gemb, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Precompute contribution tables: contrib[j][byte][h] = sum_e emb[j,byte,e] * W1[j*E+e, h]
    contrib = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        for b in range(256):
            contrib[j, b] = emb[j, b] @ W1[j * E:(j + 1) * E]

    # Pack weights.bin
    # header: magic, d, H, C
    out = struct.pack("<4i", 0x454D4244, d, H, C)
    out += contrib.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Embedding-MLP inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: int32 magic(0x454D4244), d, H, C;
 * float32 contrib[d][256][H], hid_bias[H], out_w[H][C], out_bias[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *contrib = (const float *)(hd + 4);
    const float *hid_bias = contrib + (long)d * 256 * H;
    const float *out_w = hid_bias + H;
    const float *out_bias = out_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(h_pre, hid_bias, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *ctab = contrib + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) h_pre[u] += ctab[u];
        }
        for (int u = 0; u < H; u++) h[u] = h_pre[u] > 0.0f ? h_pre[u] : 0.0f;

        memcpy(scores, out_bias, C * sizeof(float));
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu != 0.0f) {
                const float *w = out_w + (long)u * C;
                for (int c = 0; c < C; c++) scores[c] += hu * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```