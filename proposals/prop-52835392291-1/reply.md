```hypothesis
Family: label-cnn1d (1D CNN with per-position normalization).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture. A tiny 1D CNN (8 filters, kernel 3) with per-position z-scoring learns these patterns with ~180 parameters and ~1500 FLOPs/item, far cheaper than an MLP.
Failure signal: If dev accuracy does not exceed label-linear by ≥1% the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with per-position normalization for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d (K=8, L=3, valid, ReLU) -> global max pool -> linear (2 classes).
Weights format: magic 0x434E4E31, d, K, L, C; float32 mean[d], std[d], conv_W[K][L], conv_b[K], fc_W[C][K], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K, L = 8, 3          # 8 filters, kernel size 3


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

    # per-position normalization (float64 for stability)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)   # (n, d)

    # windowed view for valid convolution
    W = d - L + 1
    X_win = np.lib.stride_tricks.sliding_window_view(X_norm, L, axis=1)   # (n, W, L)

    # initialize parameters
    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_W = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_W = (rng.normal(0, math.sqrt(2.0 / K), (C, K))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_win = X_win[idx]          # (b, W, L)
            yy = y[idx]                 # (b,)
            b = len(yy)

            # forward
            z = np.einsum('bwl,kl->bwk', x_win, conv_W) + conv_b   # (b, W, K)
            h = np.maximum(z, 0)
            p = h.max(axis=1)                                    # (b, K)
            logits = p @ fc_W.T + fc_b                           # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                                  # (b, C)

            # gradients
            dfc_W = dlogits.T @ p + L2 * fc_W
            dfc_b = dlogits.sum(axis=0)
            dp = dlogits @ fc_W                                  # (b, K)

            # max-pool backward
            dh = np.zeros_like(h)
            max_idx = h.argmax(axis=1)                           # (b, K)
            for i in range(b):
                for k in range(K):
                    dh[i, max_idx[i, k], k] = dp[i, k]

            # ReLU backward
            dz = dh * (z > 0)

            # conv backward
            dconv_W = np.einsum('bwk,bwl->kl', dz, x_win) + L2 * conv_W
            dconv_b = dz.sum(axis=(0, 1))

            grads = [dconv_W, dconv_b, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, L, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || L <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int W = d - L + 1;                     // 62
    long expected = 20L + 4L * (2L*d + (long)K*L + K + (long)C*K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)K * L;
    const float *fc_W   = conv_b + K;
    const float *fc_b   = fc_W   + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *z = malloc((long)W * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d valid + ReLU
        for (int f = 0; f < K; f++) {
            const float *wf = conv_W + (long)f * L;
            float bf = conv_b[f];
            for (int w = 0; w < W; w++) {
                float sum = bf;
                for (int l = 0; l < L; l++) sum += xnorm[w + l] * wf[l];
                z[(long)w * K + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < K; f++) {
            float mx = -1e30f;
            for (int w = 0; w < W; w++) {
                float v = z[(long)w * K + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pool[f] * fc_W[(long)c * K + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```