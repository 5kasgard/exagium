```hypothesis
Propose "label-embmlp": position-specific byte embeddings (dim 32) summed and passed through a ReLU MLP (hidden 64). This captures cross-position interactions better than label-linear while having fewer parameters (137k vs 266k), reducing overfitting on 24k examples. If dev accuracy ≤ 0.3375 or inference cost ≥ 7359 Ir/item, the model fails its goal.
```

```python
"""label-embmlp: position-specific embeddings + one ReLU layer for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4C424D45, d, E, H, C; then float32 arrays:
  embed[d][256][E], W1[E][H], b1[H], W2[H][C], b2[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 32        # embedding dimension per position
H = 64        # hidden layer size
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embed: (d, 256, E)
    scale_embed = math.sqrt(6.0 / (256 + E))
    embed = (rng.uniform(-1, 1, (d, 256, E)) * scale_embed).astype(np.float32)
    # W1: (E, H)
    scale_w1 = math.sqrt(6.0 / (E + H))
    W1 = (rng.uniform(-1, 1, (E, H)) * scale_w1).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    scale_w2 = math.sqrt(6.0 / (H + C))
    W2 = (rng.uniform(-1, 1, (H, C)) * scale_w2).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = xb.shape[0]

            # Forward
            # Sum embeddings: (b, E)
            summed = np.zeros((bsize, E), np.float32)
            for j in range(d):
                summed += embed[j, xb[:, j], :]

            hidden_pre = summed @ W1 + b1          # (b, H)
            hidden = np.maximum(hidden_pre, 0)     # ReLU
            logits = hidden @ W2 + b2              # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            dlogits = (probs / bsize).astype(np.float32)

            # Gradients
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T
            dhidden_pre = dhidden * (hidden_pre > 0)
            dW1 = summed.T @ dhidden_pre + L2 * W1
            db1 = dhidden_pre.sum(axis=0)
            dsummed = dhidden_pre @ W1.T

            dembed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(dembed[j], xb[:, j], dsummed)

            grads = [dembed, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x4C424D45  # 'L','B','M','E' little-endian
    header = struct.pack("<5i", magic, d, E, H, C)
    # Flatten in order: embed, W1, b1, W2, b2 (all row-major, float32 little-endian)
    body = (
        embed.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float summed[E];
    float hidden_pre[H];
    float hidden[H];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // summed = sum_j embed[j][xi[j]]
        for (int e = 0; e < E; e++) summed[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *emb_row = embed + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) summed[e] += emb_row[e];
        }

        // hidden_pre = summed * W1 + b1
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int e = 0; e < E; e++) acc += summed[e] * W1[(long)e * H + h];
            hidden_pre[h] = acc;
        }

        // ReLU
        for (int h = 0; h < H; h++) hidden[h] = hidden_pre[h] > 0.0f ? hidden_pre[h] : 0.0f;

        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```