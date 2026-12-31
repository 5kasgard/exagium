```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that a linear per-position model cannot capture. A tiny 1D CNN (8 filters, kernel=5) on z-scored sequences learns derivative/edge detectors and frequency-selective filters. Expected win: >2% accuracy over label-linear at ~2x inference cost. Failure sign: dev accuracy ≤ label-linear + 0.5%.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1D(8 filters, kernel=5, padding=same) → ReLU → GlobalMaxPool → Dense(2)
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian): magic(0x434E4E31), d, C, F, K; float32 mean[d], std[d]; W_conv[F][K], b_conv[F]; W_dense[F][C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 5          # 8 filters, kernel size 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization (same as label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)
    Xn = Xn[:, :, None]                               # (n, d, 1)

    # He init for Conv1D: W_conv[F, K, 1], b_conv[F]
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K, 1)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    # Dense: W_dense[F, C], b_dense[C]  (after global max pool over d positions)
    W_dense = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d, 1)
        B = x.shape[0]
        # Conv1D with padding='same' (manual)
        pad = K // 2
        xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
        # im2col
        col = np.lib.stride_tricks.sliding_window_view(xp, (K, 1), axis=(1, 2)).squeeze(-1)  # (B, d, K)
        # (B, d, K) @ (F, K, 1)^T -> (B, d, F)
        h = np.einsum('bdk,fk->bdf', col, W_conv[:, :, 0]) + b_conv  # (B, d, F)
        h = np.maximum(h, 0)  # ReLU
        # Global max pool over time (axis=1)
        h = h.max(axis=1)     # (B, F)
        # Dense
        logits = h @ W_dense + b_dense  # (B, C)
        return logits, h

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)                    # (B, C)
            # Dense grads
            dW_dense = h.T @ g + L2 * W_dense
            db_dense = g.sum(axis=0)
            # Backprop through max pool: need argmax positions
            # Recompute to get argmax (could cache, but batches are small)
            B = xb.shape[0]
            pad = K // 2
            xp = np.pad(xb, ((0, 0), (pad, pad), (0, 0)), mode='constant')
            col = np.lib.stride_tricks.sliding_window_view(xp, (K, 1), axis=(1, 2)).squeeze(-1)
            pre = np.einsum('bdk,fk->bdf', col, W_conv[:, :, 0]) + b_conv  # (B, d, F)
            h_pre = np.maximum(pre, 0)
            # argmax over time for each filter
            argmax_t = h_pre.argmax(axis=1)  # (B, F)
            # Gradient wrt h_pre: only max positions get gradient
            gh_pre = np.zeros_like(h_pre)
            gh_pre[np.arange(B)[:, None], argmax_t, np.arange(F)] = (g @ W_dense.T)  # (B, F)
            # ReLU mask
            gh_pre *= (pre > 0).astype(np.float32)
            # Conv grads
            # dW_conv[f, k] = sum_b sum_t gh_pre[b, t, f] * col[b, t, k]
            dW_conv = np.einsum('btf,btk->fk', gh_pre, col).astype(np.float32) + L2 * W_conv[:, :, 0]
            db_conv = gh_pre.sum(axis=(0, 1)).astype(np.float32)

            grads = [dW_conv[:, :, None], db_conv, dW_dense, db_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, C, F, K
    out = struct.pack("<5i", 0x434E4E31, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()   # (F, K, 1) -> flat
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()  # (F, C)
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1D(F=8, K=5, padding=same) -> ReLU -> GlobalMaxPool -> Dense(C=2)
 * Output: one byte per record (argmax class). Weights format matches train.py. */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;                 // [F][K]
    const float *b_conv = W_conv + F * K;         // [F]
    const float *W_dense = b_conv + F;            // [F][C]
    const float *b_dense = W_dense + F * C;       // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));  // (d, F)
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1D with padding='same'
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global max pool over time
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];  // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```