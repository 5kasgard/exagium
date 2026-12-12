```hypothesis
Family: label-skipgram-linear. A linear model on positional one-hot features (like label-linear) augmented with hashed skip-gram features (byte pairs at distances 1..4). Skip-grams capture non-local dependencies (e.g., "t...e" in "the") that fixed-order n-grams miss, while hashing keeps the feature space fixed and small. The model remains a single linear layer, so inference is fast (two table lookups per position plus one per template). If dev accuracy does not exceed label-kn (0.5157) or is not competitive with label-gbdt (0.3923) at far lower cost, the hypothesis fails.
```

```python
"""label-skipgram-linear: linear model on positional one-hot + hashed skip-gram features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x4C534B31, d, H=0, C, hash_dim, num_templates;
float32 bias[C], T_pos[16][256][C], W_skip[hash_dim][C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HASH_DIM = 8192
HASH_MULT = 11400714819323198485  # 64-bit multiplicative hash constant
TEMPLATES = []  # list of (template_id, i, d)
tid = 0
for d in range(1, 5):
    for i in range(0, 16 - d):
        TEMPLATES.append((tid, i, d))
        tid += 1
NUM_TEMPLATES = len(TEMPLATES)  # 54
POS_DIM = 16 * 256


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash_indices(template_id, b1, b2):
    # b1, b2 are uint8 arrays of same length
    key = (np.uint64(template_id) * 65536 +
           np.uint64(b1) * 256 +
           np.uint64(b2))
    key = key * np.uint64(HASH_MULT)
    return (key >> 50).astype(np.int64)  # 64-14=50, since HASH_DIM=2^14


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.zeros(C, np.float32)
    T_pos = (rng.uniform(-1, 1, (16, 256, C)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_skip = (rng.uniform(-1, 1, (HASH_DIM, C)) * math.sqrt(6.0 / HASH_DIM)).astype(np.float32)
    params = [bias, T_pos, W_skip]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            logits = bias[None, :]  # (1, C)
            for j in range(16):
                logits += T_pos[j, xb[:, j], :]
            for tid, i, d in TEMPLATES:
                h = hash_indices(tid, xb[:, i], xb[:, i + d])
                logits += W_skip[h, :]

            # Softmax + gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad = probs / B  # (B, C)

            # Gradients
            g_bias = grad.sum(axis=0)
            g_T_pos = np.zeros_like(T_pos)
            for j in range(16):
                np.add.at(g_T_pos[j], xb[:, j], grad)
            g_W_skip = np.zeros_like(W_skip)
            for tid, i, d in TEMPLATES:
                h = hash_indices(tid, xb[:, i], xb[:, i + d])
                np.add.at(g_W_skip, h, grad)

            # L2 regularization
            g_T_pos += L2 * T_pos
            g_W_skip += L2 * W_skip

            grads = [g_bias, g_T_pos, g_W_skip]
            t += 1
            for p, gr, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H=0, C, hash_dim, num_templates
    header = struct.pack("<6i", 0x4C534B31, 16, 0, C, HASH_DIM, NUM_TEMPLATES)
    out = header + bias.astype("<f4").tobytes() + T_pos.astype("<f4").tobytes() + W_skip.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-skipgram-linear inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index.
 * Weights format: int32 magic(0x4C534B31), d, H, C, hash_dim, num_templates;
 * float32 bias[C], T_pos[16][256][C], W_skip[hash_dim][C]. */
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

static inline uint64_t hash_skip(uint32_t tid, uint8_t b1, uint8_t b2) {
    uint64_t key = (uint64_t)tid * 65536 + (uint64_t)b1 * 256 + b2;
    key *= 11400714819323198485ULL;
    return key >> 50;  // HASH_DIM = 8192 = 2^14
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4C534B31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], hash_dim = hd[4], num_templates = hd[5];
    if (d != 16 || H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 24 + 4L * (C + 16 * 256 * C + (long)hash_dim * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 6);
    const float *T_pos = bias + C;
    const float *W_skip = T_pos + 16 * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    // Templates: distances 1..4, all start positions
    struct { int i, d; } tmpl[54];
    int tc = 0;
    for (int dist = 1; dist <= 4; dist++) {
        for (int i = 0; i <= 16 - dist; i++) {
            tmpl[tc].i = i; tmpl[tc].d = dist; tc++;
        }
    }

    for (long idx = 0; idx < N; idx++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", idx, k); return 3; }

        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < 16; j++) {
            const float *tp = T_pos + (j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += tp[c];
        }
        for (int t = 0; t < num_templates; t++) {
            int i = tmpl[t].i, d = tmpl[t].d;
            uint64_t h = hash_skip(t, xi[i], xi[i + d]);
            const float *wp = W_skip + h * C;
            for (int c = 0; c < C; c++) acc[c] += wp[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```