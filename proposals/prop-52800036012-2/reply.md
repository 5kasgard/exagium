```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: Anomalies are local temporal perturbations (spikes, level shifts, frequency changes) in smooth sinusoids. Per-position linear models ignore temporal context; a small 1D CNN learns local shape detectors (edges, curvature, periodicity breaks) that are translation-invariant via global average pooling. 16 filters of width 5 yield ~130 params—trainable in seconds, negligible inference cost.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference >2× label-linear cycles/item.
```

```python
"""label-conv1d: 1D conv (1->16, k=5) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x434E5631, d, K, F, C; float32 mean[d], std[d], W[K][F], b[K], W2[K][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, F = 16, 5          # 16 filters, width 5
C = 2                 # binary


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
    assert d == 64 and all(t == "ordinal" for t in card["input"]["types"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score (float64 for stats)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float64) - mu) / sd).astype(np.float32)   # (n, d)

    # conv1d: valid padding -> (n, d-F+1, K)
    # initialize W: (K, F), b: (K,)
    W = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(K, np.float32)
    # linear: W2 (K, C), b2 (C,)
    W2 = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (B, d) -> (B, K) pooled features
        B = z.shape[0]
        # im2col: (B, d-F+1, F)
        cols = np.lib.stride_tricks.sliding_window_view(z, F, axis=1)  # (B, 60, 5)
        # conv: (B, 60, K)
        conv = np.einsum('bij,kj->bik', cols, W) + b  # (B, 60, K)
        relu = np.maximum(conv, 0)
        pool = relu.mean(axis=1)                       # (B, K)
        logits = pool @ W2 + b2                        # (B, C)
        return logits, pool, relu, cols

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, pool, relu, cols = forward(z)
            g = softmax_grad(logits, yy)                 # (B, C)

            # grad W2, b2
            gW2 = pool.T @ g + L2 * W2
            gb2 = g.sum(axis=0)

            # backprop through pool (avg over 60 positions)
            gpool = g @ W2.T                             # (B, K)
            grelu = gpool[:, None, :] / (d - F + 1)      # (B, 1, K) broadcast to (B, 60, K)
            grelu[relu == 0] = 0.0

            # grad W, b
            # gW: (K, F) = sum_B sum_pos grelu[b,pos,k] * cols[b,pos,j]
            gW = np.einsum('bik,bij->kj', grelu, cols) + L2 * W
            gb = grelu.sum(axis=(0, 1))

            grads = [gW, gb, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    # magic, d, K, F, C
    hdr = struct.pack("<5i", 0x434E5631, d, K, F, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W.astype("<f4").tobytes() +
        b.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights: magic 0x434E5631, d, K, F, C; float32 mean[d], std[d], W[K][F], b[K], W2[K][C], b2[C].
 * Conv1d valid (d-F+1 positions), ReLU, global avg pool, linear, argmax. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64 || F != 5 || K != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int P = d - F + 1;                     // 60 positions
    long expected = 20L + 4L * (2L * d + (long)K * F + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W    = std + d;           // [K][F]
    const float *b    = W + (long)K * F;   // [K]
    const float *W2   = b + K;             // [K][C]
    const float *b2   = W2 + (long)K * C;  // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z   = malloc(sizeof(float) * d);
    float *col = malloc(sizeof(float) * F);
    float *conv = malloc(sizeof(float) * K);
    float *pool = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // global avg pool accumulators
        for (int kk = 0; kk < K; kk++) pool[kk] = 0.0f;

        // conv valid
        for (int p = 0; p < P; p++) {
            for (int kk = 0; kk < K; kk++) {
                float acc = b[kk];
                const float *w = W + (long)kk * F;
                for (int f = 0; f < F; f++) acc += z[p + f] * w[f];
                if (acc > 0.0f) pool[kk] += acc;
            }
        }
        for (int kk = 0; kk < K; kk++) pool[kk] /= P;

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int kk = 0; kk < K; kk++) acc += pool[kk] * W2[(long)kk * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```