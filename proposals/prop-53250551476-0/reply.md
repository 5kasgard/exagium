```hypothesis
Family: label-tinycnn — a 1D CNN with 16 filters (kernel 3), ReLU, global average pooling, and a linear head.
Why: anomalies are local (spike), step-like (level shift), or spectral (frequency change); a tiny CNN captures these shift-invariant patterns better than a linear per-byte model while adding only ~2k FLOPs/item.
Failure signal: dev accuracy ≤ label-linear + 0.5% (i.e., no meaningful gain over the linear baseline).
```
```python
"""label-tinycnn: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: 16 filters, kernel 3, ReLU, global average pooling, linear to 2 classes.
Training: Adam lr=1e-3, L2=1e-4, batch 64, 30 epochs, deterministic seed 1.
Weights format (little-endian):
  magic=0x434E4E31 ('CNN1'), d=64, k=3, F=16, C=2, mean, std (float32)
  conv_w[F][k], conv_b[F], linear_w[F][C], linear_b[C] (all float32)
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
F, K = 16, 3  # filters, kernel size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2 and K == 3

    # global normalization
    mean = float(X_bytes.mean())
    std = float(X_bytes.std() or 1.0)
    X = (X_bytes.astype(np.float32) - mean) / std  # (N, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    linear_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    N = X.shape[0]
    steps_per_epoch = (N + BATCH - 1) // BATCH

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (B, d)
            yy = y[idx]

            # im2col
            x_col = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)  # (B, d-K+1, K)
            # conv
            conv_out = np.einsum('bik,fk->bif', x_col, conv_w) + conv_b     # (B, L, F)  L=d-K+1
            relu_out = np.maximum(conv_out, 0)
            # global average pooling
            feat = relu_out.mean(axis=1)                                    # (B, F)
            # linear
            logits = feat @ linear_w + linear_b                             # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)              # (B, C)

            # backward
            grad_linear_w = feat.T @ grad_logits + L2 * linear_w
            grad_linear_b = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ linear_w.T                            # (B, F)
            grad_avg = grad_feat[:, None, :] / (d - K + 1)                  # (B, 1, F)
            grad_relu = grad_avg * (conv_out > 0)                           # (B, L, F)
            grad_conv_w = np.einsum('bik,bif->fk', x_col, grad_relu) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0, 1))

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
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
    header = struct.pack("<6i2f", magic, d, K, F, C, 0, mean, std)  # last int unused (padding for alignment)
    # Note: we use 6 ints + 2 floats = 32 bytes header. The 6th int is a placeholder for future use.
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0 or 1).
 * Weights format: magic=0x434E4E31, d=64, k=3, F=16, C=2, mean, std (float32),
 *   conv_w[F][k], conv_b[F], linear_w[F][C], linear_b[C] (all float32, little-endian). */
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
    if (nw < 32) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    float mean = ((float *)(hd + 6))[0];
    float std  = ((float *)(hd + 6))[1];
    if (d != 64 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    size_t expected = 32 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 32);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *linear_w = p; p += F * C;
    const float *linear_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc((d - K + 1) * F * sizeof(float));
    float *feat = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean) / std;

        // convolution + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            const float *w = conv_w + f * K;
            for (int t = 0; t < L; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += x_norm[t + kk] * w[kk];
                conv_out[t * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < L; t++) sum += conv_out[t * F + f];
            feat[f] = sum / L;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = linear_b[c];
            for (int f = 0; f < F; f++) acc += feat[f] * linear_w[f * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(feat); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```