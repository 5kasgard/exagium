```hypothesis
Family: label-conv1d. A tiny 1D CNN (16 filters, kernel 5, valid convolution, global average pooling, dense to 2 classes) with per-position input normalization. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; convolution captures them better than per-sample linear models. If dev accuracy does not exceed label-linear by ≥1% or CPU cost per item more than doubles, the hypothesis fails.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> 1D conv (16 filters, kernel 5, valid) -> ReLU -> global avg pool -> dense(2).
Exported binary: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_dense[F*C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
F, K = 16, 5          # filters, kernel size
C = 2                 # classes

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
    n, d = X.shape
    assert d == 64 and C == card["classes"]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std   # (n, d)

    # He init for ReLU
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # forward
            B = x.shape[0]
            # conv valid: output length L = d - K + 1 = 60
            L = d - K + 1
            conv_out = np.zeros((B, F, L), np.float32)
            for f in range(F):
                for p in range(L):
                    conv_out[:, f, p] = np.dot(x[:, p:p+K], W_conv[f]) + b_conv[f]
            h = np.maximum(conv_out, 0)                 # ReLU
            pool = h.mean(axis=2)                       # (B, F)
            logits = pool @ W_dense + b_dense           # (B, C)

            # softmax cross-entropy gradient
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                     # (B, C)

            # backward
            grad_W_dense = pool.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T          # (B, F)

            grad_h = grad_pool[:, :, None] / L          # (B, F, 1) broadcast to (B, F, L)
            grad_h = grad_h * (conv_out > 0)            # ReLU grad

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for p in range(L):
                    grad_W_conv[f] += np.dot(grad_h[:, f, p], x[:, p:p+K])
                    grad_b_conv[f] += grad_h[:, f, p].sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E5631  # 'CNV1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d],
 *   W_conv[F*K], b_conv[F], W_dense[F*C], b_dense[C].
 * Convolution valid, ReLU, global average pool, dense, argmax. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int L = d - K + 1;  // 60

    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * L);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv valid + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (size_t)f * K;
            float bf = b_conv[f];
            for (int p = 0; p < L; p++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) acc += xn[p + kk] * wf[kk];
                conv_out[f * L + p] = acc > 0 ? acc : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < L; p++) sum += conv_out[f * L + p];
            pool[f] = sum / L;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float acc = b_dense[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_dense[(size_t)f * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```