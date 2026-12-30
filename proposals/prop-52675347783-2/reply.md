```hypothesis
Family: label-conv1d – a tiny 1D CNN with per-position z-scoring, 8 filters of kernel 3, ReLU, global max-pooling, and a 2-class dense head.
Why: anomalies are local (spike) or spectral (frequency change); a width-3 convolution can detect both while sharing weights across 64 time steps. Per-position normalization matches the sinusoid’s non-stationary mean/variance.
Failure signal: dev accuracy ≤ label-linear + 0.5 % (i.e., no meaningful gain over the linear baseline).
```

```python
"""label-conv1d: 1D CNN for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, pad=same) -> ReLU -> GlobalMaxPool -> Dense(2).
Exported weights: magic 0x434F4E56, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
F, K = 8, 3          # filters, kernel size
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
EPS = 1e-6

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = (rng.standard_normal((F, K), dtype=np.float32) * math.sqrt(2.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.standard_normal((F, C), dtype=np.float32) * math.sqrt(2.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (b, d)
        # conv1d same padding: pad one zero on each side
        xb_pad = np.pad(xb, ((0,0),(1,1)), mode='constant')   # (b, d+2)
        # im2col
        col = np.lib.stride_tricks.sliding_window_view(xb_pad, K, axis=1)  # (b, d, K)
        # (b, d, K) @ (K, F) -> (b, d, F)
        conv_out = np.einsum('bdk,kf->bdf', col, conv_w) + conv_b
        relu = np.maximum(conv_out, 0)
        pool = relu.max(axis=1)                         # (b, F)
        logits = pool @ dense_w + dense_b                # (b, C)
        return logits, pool, relu, col

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        maxl = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - maxl)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)                          # (b, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pool, relu, col = forward(xb)
            g = loss_grad(logits, yb)                   # (b, C)
            # dense grads
            g_dense_w = pool.T @ g + L2 * dense_w
            g_dense_b = g.sum(axis=0)
            # pool grad
            g_pool = g @ dense_w.T                      # (b, F)
            # relu grad
            g_relu = g_pool[:, None, :] * (relu > 0)    # (b, d, F)
            # conv grads
            g_conv_w = np.einsum('bdk,bdf->kf', col, g_relu) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0,1))
            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    hdr = struct.pack("<5i", magic, d, C, F, K)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   uint32_t magic=0x434F4E56, int32_t d, C, F, K;
 *   float mean[d], std[d];
 *   float conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C].
 * No external deps, single-thread, validates buffer sizes. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L*(2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld: %u bytes, expected %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];
        /* conv1d same padding (K=3) */
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;          // -1,0,1
                    if (idx >= 0 && idx < d) acc += xn[idx] * kw[kk];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0;   // ReLU
            }
        }
        /* global max pool */
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];                // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }
        /* dense */
        for (int c = 0; c < C; c++) {
            float acc = dense_b[c];
            for (int f = 0; f < F; f++)
                acc += pool[f] * dense_w[f * C + c];
            logits[c] = acc;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```