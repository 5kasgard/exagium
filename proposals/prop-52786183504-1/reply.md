```hypothesis
Family: label-diff — logistic regression on original bytes plus first and second differences (189 features).
Why: Anomalies manifest in temporal derivatives: spikes produce large isolated 1st differences, level shifts produce paired 1st differences at boundaries, frequency changes alter 2nd difference patterns. A linear model on [x, ∇x, ∇²x] captures these with only ~3× the features of label-linear, keeping inference extremely fast.
Failure signal: Dev accuracy ≤ label-linear (differences don't help or linear separation insufficient).
```
```python
"""label-diff: logistic regression on original + 1st/2nd differences for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x44494646, d_orig, d_diff1, d_diff2, C; float32 mu[D], sd[D], W[D,C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # 'DIFF'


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

    # Build features: original (d), 1st diff (d-1), 2nd diff (d-2)
    Xf = X.astype(np.float32)
    diff1 = Xf[:, 1:] - Xf[:, :-1]           # (n, d-1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]     # (n, d-2)
    Z = np.concatenate([Xf, diff1, diff2], axis=1).astype(np.float32)  # (n, D)
    D = Z.shape[1]

    # Per-feature z-score
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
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

    # Pack weights
    out = struct.pack("<5i", MAGIC, d, d - 1, d - 2, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: original (64), 1st diff (63), 2nd diff (62) = 189.
 * Each feature z-scored with stored mu/sd, then linear + softmax, argmax class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_orig = hd[1], d_diff1 = hd[2], d_diff2 = hd[3], C = hd[4];
    if (d_orig != 64 || d_diff1 != 63 || d_diff2 != 62 || C != 2) {
        fprintf(stderr, "unexpected dims: %d %d %d %d\n", d_orig, d_diff1, d_diff2, C); return 3;
    }
    int D = d_orig + d_diff1 + d_diff2;  // 189
    size_t expected = 20 + (size_t)D * 4 * 2 + (size_t)D * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + D;
    const float *W = sd + D;
    const float *b = W + (size_t)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_orig) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_orig); return 3; }

        // original features (0..63)
        for (int j = 0; j < d_orig; j++) {
            float v = (float)xi[j];
            feat[j] = (v - mu[j]) / sd[j];
        }
        // 1st differences (64..126)
        for (int j = 0; j < d_diff1; j++) {
            float v = (float)xi[j + 1] - (float)xi[j];
            int idx = d_orig + j;
            feat[idx] = (v - mu[idx]) / sd[idx];
        }
        // 2nd differences (127..188)
        for (int j = 0; j < d_diff2; j++) {
            float v = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];
            int idx = d_orig + d_diff1 + j;
            feat[idx] = (v - mu[idx]) / sd[idx];
        }

        // linear + softmax (argmax)
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < D; j++) {
            scores[0] += feat[j] * W[(size_t)j * C + 0];
            scores[1] += feat[j] * W[(size_t)j * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```