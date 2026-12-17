```hypothesis
Family: label-cnn1d (tiny 1D CNN with shared temporal filters). The anomalies (spike, level shift, frequency change) are local temporal patterns in 64-sample quantized sinusoids. A 1D CNN with kernel=3 and 16 filters can detect these patterns via weight sharing across time, while a linear model cannot. Global average pooling yields translation invariance. Expected win: >2% accuracy gain over label-linear at ~3k MACs/item (vs ~1k for linear). Failure mode: if anomalies are not locally coherent or the model overfits the tiny training set (4k samples), dev accuracy matches or falls below linear.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: per-position z-score encoding -> Conv1d(kernel=3, filters=16, padding=1) -> ReLU
-> GlobalAvgPool -> Dense(2). Trained with Adam (lr=3e-3, L2=1e-4), batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x434E4E31, d, F, C, K=3
  float32 T[d][256]          # per-position z-score tables
  float32 conv_w[F][K]       # conv weights
  float32 conv_b[F]          # conv biases
  float32 dense_w[F][C]      # dense weights
  float32 dense_b[C]         # dense biases
"""
import json, math, os, struct, sys

import numpy as np

# Ensure single-threaded BLAS if present
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2 and d == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-score tables T[j][v] for v in 0..255
    T = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        if sd == 0:
            sd = 1.0
        T[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # Encoded input Z (n, d)
    Z = np.empty((X.shape[0], d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = T[j, X[:, j]]

    n = Z.shape[0]

    # Parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    dense_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Pre-allocate buffers for speed
    x_pad = np.zeros((BATCH, d + 2), dtype=np.float32)  # padding=1
    patches = np.zeros((BATCH, d, K), dtype=np.float32)
    conv_out = np.zeros((BATCH, d, F), dtype=np.float32)
    h = np.zeros((BATCH, d, F), dtype=np.float32)
    a = np.zeros((BATCH, F), dtype=np.float32)
    s = np.zeros((BATCH, C), dtype=np.float32)
    probs = np.zeros((BATCH, C), dtype=np.float32)
    ds = np.zeros((BATCH, C), dtype=np.float32)
    da = np.zeros((BATCH, F), dtype=np.float32)
    dh = np.zeros((BATCH, d, F), dtype=np.float32)
    dconv = np.zeros((BATCH, d, F), dtype=np.float32)
    dx_patches = np.zeros((BATCH, d, K), dtype=np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s_idx in range(0, n, BATCH):
            idx = order[s_idx:s_idx + BATCH]
            bsz = len(idx)
            if bsz == 0:
                continue
            z = Z[idx]          # (bsz, d)
            yy = y[idx]         # (bsz,)

            # Pad (zero padding)
            x_pad[:bsz, 1:d+1] = z
            # Patches: (bsz, d, K)
            patches[:bsz, :, 0] = x_pad[:bsz, 0:d]
            patches[:bsz, :, 1] = x_pad[:bsz, 1:d+1]
            patches[:bsz, :, 2] = x_pad[:bsz, 2:d+2]

            # Forward: conv
            # conv_out[b, p, f] = sum_k patches[b,p,k] * conv_w[f,k] + conv_b[f]
            np.einsum('bpk,fk->bpf', patches[:bsz], conv_w, out=conv_out[:bsz])
            conv_out[:bsz] += conv_b
            # ReLU
            np.maximum(conv_out[:bsz], 0, out=h[:bsz])
            # GlobalAvgPool
            h[:bsz].mean(axis=1, out=a[:bsz])
            # Dense
            a[:bsz] @ dense_w, out=s[:bsz])
            s[:bsz] += dense_b
            # Softmax
            s_max = s[:bsz].max(axis=1, keepdims=True)
            np.exp(s[:bsz] - s_max, out=probs[:bsz])
            probs[:bsz] /= probs[:bsz].sum(axis=1, keepdims=True)

            # Loss gradient (cross-entropy)
            probs[np.arange(bsz), yy] -= 1.0
            ds[:bsz] = probs[:bsz] / bsz

            # Backward: dense
            da[:bsz] = ds[:bsz] @ dense_w.T
            # dense_w grad
            grad_dense_w = a[:bsz].T @ ds[:bsz] + L2 * dense_w
            grad_dense_b = ds[:bsz].sum(axis=0)

            # Backward: pool -> ReLU -> conv
            dh[:bsz] = da[:bsz][:, None, :] / d
            dconv[:bsz] = dh[:bsz] * (conv_out[:bsz] > 0)
            # conv_w grad
            grad_conv_w = np.einsum('bpk,bpf->fk', patches[:bsz], dconv[:bsz]) + L2 * conv_w
            grad_conv_b = dconv[:bsz].sum(axis=(0, 1))

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, F, C, K)
    # T: d*256 floats
    # conv_w: F*K, conv_b: F, dense_w: F*C, dense_b: C
    out = header + T.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, F, C, K=3
 *   float32 T[d][256]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 dense_w[F][C], dense_b[C]
 */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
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
    int d = hd[1], F = hd[2], C = hd[3], K = hd[4];
    if (C != 2 || K != 3 || d != 64 || F <= 0 || F > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size: header(20) + T(d*256) + conv_w(F*K) + conv_b(F) + dense_w(F*C) + dense_b(C)
    long expected = 20 + 4L * ((long)d * 256 + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *conv_w = T + (long)d * 256;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float x_pad[66];          // d+2
    float conv_out[64];       // d * F, but we compute per filter
    float avg[16];            // F <= 16 in practice, but allocate max 256
    float scores[2];          // C=2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Encode: per-position z-score lookup
        x_pad[0] = 0.0f;
        for (int j = 0; j < d; j++) {
            x_pad[j + 1] = T[(long)j * 256 + xi[j]];
        }
        x_pad[d + 1] = 0.0f;

        // Conv + ReLU + GlobalAvgPool per filter
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) {
                float acc = conv_b[f];
                acc += conv_w[(long)f * K + 0] * x_pad[p + 0];
                acc += conv_w[(long)f * K + 1] * x_pad[p + 1];
                acc += conv_w[(long)f * K + 2] * x_pad[p + 2];
                if (acc > 0.0f) sum += acc;
            }
            avg[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sc = dense_b[c];
            for (int f = 0; f < F; f++) {
                sc += avg[f] * dense_w[(long)f * C + c];
            }
            scores[c] = sc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```