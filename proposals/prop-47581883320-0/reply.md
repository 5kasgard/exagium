```hypothesis
Family: label-neighbor (linear logistic regression with 4-connected neighbor interaction features).
Why: The 8x8 digit images have strong spatial structure; products of normalized adjacent pixels capture local stroke orientations and curvatures that a purely linear model misses. Only 112 extra features (right/down neighbors) over the 64 pixels, keeping inference fast (~5× label-linear FLOPs) while adding expressive power.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or instructions/item > 25000.
```
```python
"""label-neighbor: linear logistic regression with 4-connected neighbor interaction features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4E425231 ('NBR1'), d, num_pairs, C; float32 means[d], stds[d];
uint8 pairs[num_pairs*2]; float32 W[(d+num_pairs)][C] row-major; float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4E425231  # 'NBR1'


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64, "expected 8x8 input"

    # 4-connected neighbor pairs (right, down) to avoid duplicates
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:
                pairs.append((idx, idx + 1))      # right
            if r < 7:
                pairs.append((idx, idx + 8))      # down
    pairs = np.array(pairs, dtype=np.uint8)
    num_pairs = len(pairs)
    K = d + num_pairs  # total features

    # Normalize pixels (z-score per position)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd

    # Build feature matrix: [normalized pixels, pairwise products]
    n = Xn.shape[0]
    Z = np.empty((n, K), dtype=np.float32)
    Z[:, :d] = Xn
    for p, (i, j) in enumerate(pairs):
        Z[:, d + p] = Xn[:, i] * Xn[:, j]

    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + bias
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, num_pairs, C)
    out += mu.tobytes() + sd.tobytes()
    out += pairs.tobytes()
    out += W.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-neighbor: linear logistic regression with 4-connected neighbor interactions.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels). Output: 1 byte class (0..9). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4E425231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], num_pairs = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    int K = d + num_pairs;
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)num_pairs * 2 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *means = (float *)(wb + 16);
    float *stds = means + d;
    uint8_t *pairs = (uint8_t *)(stds + d);
    float *W = (float *)(pairs + num_pairs * 2);
    float *bias = W + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize pixels
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - means[j]) / stds[j];
        }
        // Neighbor products
        for (int p = 0; p < num_pairs; p++) {
            int a = pairs[2 * p], b = pairs[2 * p + 1];
            feat[d + p] = feat[a] * feat[b];
        }
        // Linear scores
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < K; f++) {
            float v = feat[f];
            const float *wf = W + (size_t)f * C;
            for (int c = 0; c < C; c++) scores[c] += v * wf[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```