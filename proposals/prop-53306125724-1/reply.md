```hypothesis
Family: randfeat (Random Features / Extreme Learning Machine). A fixed random projection (seed 0xC0FFEE) expands 64D z-scored input to 128D ReLU features; only the output layer (128→2) is trained with Adam. This captures non-linear anomaly patterns (spikes, level shifts, frequency changes) that a linear model misses, at ~17k instructions/item. Failure: dev accuracy ≤ 0.9695 (label-linear) or cost > 51793 insn/item.
```
```python
"""randfeat: Extreme Learning Machine with fixed random projection + trained output layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

H = 128
RAND_SEED = 0xC0FFEE
TRAIN_SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x52414E46  # 'RANF'

def splitmix64_gen(seed):
    state = seed & 0xFFFFFFFFFFFFFFFF
    while True:
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        yield z

def rand_matrix(rows, cols, seed):
    gen = splitmix64_gen(seed)
    # uniform [-1, 1) using 24 bits per float
    scale = 2.0 / 16777216.0
    mat = np.empty((rows, cols), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            u = (next(gen) >> 40) & 0xFFFFFF  # 24 bits
            mat[i, j] = u * scale - 1.0
    # Xavier scaling for fan_in=rows
    mat *= math.sqrt(6.0 / rows)
    return mat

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    inv_sd = 1.0 / sd
    X_norm = ((X.astype(np.float32) - mu) * inv_sd).astype(np.float32)

    # Fixed random projection
    W_rand = rand_matrix(d, H, RAND_SEED)  # [d, H]

    # Hidden features: ReLU(X_norm @ W_rand)
    H_feat = np.maximum(X_norm @ W_rand, 0.0, dtype=np.float32)  # [n, H]

    # Train output layer (logistic regression) with Adam
    rng = np.random.default_rng(TRAIN_SEED)
    W_out = np.zeros((H, C), dtype=np.float32)
    b_out = np.zeros(C, dtype=np.float32)
    params = [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            h, yy = H_feat[idx], y[idx]
            logits = h @ W_out + b_out
            g = softmax_grad(logits, yy)
            grad_W = h.T @ g + L2 * W_out
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin: magic, d, H, C, mu[d], inv_sd[d], W_out[H][C], b_out[C]
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* randfeat infer: ./infer weights.bin in.rec N
 * Fixed random projection (splitmix64, seed 0xC0FFEE) + ReLU + trained output layer. */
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

/* splitmix64 RNG */
static uint64_t sm64_state;
static inline uint64_t sm64_next(void) {
    uint64_t z = (sm64_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52414E46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 128 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4L*d*2 + 4L*H*C + 4L*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *inv_sd = mu + d;
    const float *W_out = inv_sd + d;
    const float *b_out = W_out + (long)H * C;

    /* Generate fixed random projection matrix W_rand[d][H] row-major */
    sm64_state = 0xC0FFEE;
    float *W_rand = malloc((size_t)d * H * sizeof(float));
    const float scale = 2.0f / 16777216.0f;
    const float xavier = sqrtf(6.0f / d);
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < H; j++) {
            uint32_t u = (uint32_t)(sm64_next() >> 40) & 0xFFFFFF;
            W_rand[(size_t)i * H + j] = (u * scale - 1.0f) * xavier;
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *h = malloc(H * sizeof(float));
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) * inv_sd[j];
        }

        /* Random projection + ReLU */
        for (int j = 0; j < H; j++) h[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            float xj = x_norm[j];
            const float *w = W_rand + (size_t)j * H;
            for (int u = 0; u < H; u++) h[u] += xj * w[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;

        /* Output layer */
        logits[0] = b_out[0];
        logits[1] = b_out[1];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            logits[0] += hu * W_out[(size_t)u * C + 0];
            logits[1] += hu * W_out[(size_t)u * C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(W_rand);
    free(x_norm);
    free(h);
    return 0;
}
```