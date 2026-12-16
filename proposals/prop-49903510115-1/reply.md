```hypothesis
Family: label-cnn1d (1D convolutional net with global max-pooling).  
Why: Anomalies are local patterns (spike, level shift, frequency change) in a 64-sample sinusoid; a small 1D CNN with a few filters can detect these motifs better than a linear model while staying extremely fast (≈2.5k multiply-adds/item).  
Failure signal: If dev accuracy ≤ label-linear, the anomalies are not locally separable or the linear model on raw bytes is already optimal.
```

```python
"""label-cnn1d: 1D CNN with global max-pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: per-position z-score → Conv1D(8 filters, kernel=5, stride=1, valid) → ReLU
→ GlobalMaxPool → Linear(8→2) → Softmax. Adam lr=1e-3, L2=1e-4, batch=64, epochs=100.
Exports: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F,K], conv_b[F], fc_w[F,C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 100
F, K = 8, 5          # filters, kernel size
C = 2                # classes (from card)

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)   # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # forward
            B = x.shape[0]
            conv_out = np.zeros((B, F, d - K + 1), np.float32)
            for k in range(K):
                conv_out += x[:, k:k + conv_out.shape[2], None] * conv_w[None, :, k]
            conv_out += conv_b[None, None, :]
            h = np.maximum(conv_out, 0)                       # ReLU
            pool_idx = np.argmax(h, axis=2)                   # (B, F)
            pool_out = h[np.arange(B)[:, None], np.arange(F), pool_idx]  # (B, F)
            logits = pool_out @ fc_w + fc_b                   # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                               # (B, C)

            # backward
            dfc_w = pool_out.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool_out = dlogits @ fc_w.T                      # (B, F)

            dconv_out = np.zeros_like(conv_out)
            dconv_out[np.arange(B)[:, None], np.arange(F), pool_idx] = dpool_out
            dconv_out *= (conv_out > 0)                       # ReLU grad

            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for k in range(K):
                # x[:, k:k+T] shape (B, T), dconv_out[:, :, t] shape (B, F)
                # sum over t: for each filter f, sum_t x[b, t+k] * dconv_out[b, f, t]
                # vectorized over batch and time:
                dconv_w[:, k] = (x[:, k:k + conv_out.shape[2]].T @ dconv_out[:, :, k]).sum(axis=0)? Wait, dconv_out[:, :, k] is wrong indexing.
                # Let's do a simple loop over time (T is only 60)
            # Re-implement with explicit time loop for clarity and correctness:
            T = d - K + 1
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for t_idx in range(T):
                xt = x[:, t_idx:t_idx + K]          # (B, K)
                dct = dconv_out[:, :, t_idx]        # (B, F)
                # dconv_w[f, k] += sum_b xt[b, k] * dct[b, f]
                dconv_w += (xt.T @ dct).T           # (K, F) -> transpose to (F, K)
                dconv_b += dct.sum(axis=0)
            dconv_w += L2 * conv_w

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, F, K, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * w[kk];
                conv_out[(long)f * T + t] = sum > 0 ? sum : 0;
            }
        }

        // global max-pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[(long)f * T];
            for (int t = 1; t < T; t++) {
                float v = conv_out[(long)f * T + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[(long)f * C + c];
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