```hypothesis
Family: label-cnn1d (1D CNN with 2 conv layers + global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns in the 64-sample sinusoid windows.
A small 2-layer CNN (8→16 channels, kernel=3, GAP, linear) captures translation-invariant features
that linear per-position models miss. At ~26k FLOPs/item it should beat label-linear accuracy
at comparable or lower CPU cost. Failure: dev accuracy ≤ label-linear or instructions/item > 50k.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
Architecture: Input(64) -> Norm -> Conv1d(8, k=3, pad=1) -> ReLU -> Conv1d(16, k=3, pad=1) -> ReLU
-> GlobalAvgPool -> Linear(2). Trained with Adam, cross-entropy.
Weights format: magic=0x434E4E31, d,C1,C2,C,K; float32 mean[d],std[d], W1[C1,1,K],b1[C1], W2[C2,C1,K],b2[C2], W3[C,C2],b3[C]."""
import json, math, struct, sys

import numpy as np

C1, C2, K = 8, 16, 3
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
    n, d = X.shape
    assert d == 64 and card["classes"] == 2
    C = card["classes"]

    # Per-position z-score normalization (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / (1 * K)), (C1, 1, K))).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / (C1 * K)), (C2, C1, K))).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / C2), (C, C2))).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (b, d)
        # Conv1: pad=1
        xb_pad = np.pad(xb, ((0, 0), (1, 1)), mode='constant')  # (b, d+2)
        # (b, d, C1)
        h1 = np.zeros((xb.shape[0], d, C1), np.float32)
        for ci in range(C1):
            for k in range(K):
                h1[:, :, ci] += xb_pad[:, k:k + d] * W1[ci, 0, k]
        h1 += b1
        h1 = np.maximum(h1, 0)
        # Conv2: pad=1
        h1_pad = np.pad(h1, ((0, 0), (1, 1), (0, 0)), mode='constant')  # (b, d+2, C1)
        h2 = np.zeros((xb.shape[0], d, C2), np.float32)
        for co in range(C2):
            for ci in range(C1):
                for k in range(K):
                    h2[:, :, co] += h1_pad[:, k:k + d, ci] * W2[co, ci, k]
        h2 += b2
        h2 = np.maximum(h2, 0)
        # Global Average Pool
        gap = h2.mean(axis=1)  # (b, C2)
        # Linear
        logits = gap @ W3.T + b3  # (b, C)
        return logits, (h1, h2, gap)

    def backward(xb, yy, logits, acts, grads_out):
        h1, h2, gap = acts
        b = xb.shape[0]
        # grad_logits: (b, C)
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(b), yy] -= 1.0
        grad_logits = (P / b).astype(np.float32)
        # Linear
        grads[4] += grad_logits.T @ gap + L2 * W3  # W3
        grads[5] += grad_logits.sum(axis=0)        # b3
        grad_gap = grad_logits @ W3                # (b, C2)
        # GAP
        grad_h2 = grad_gap[:, None, :] / d         # (b, 1, C2) -> broadcast to (b, d, C2)
        # ReLU2
        grad_h2 *= (h2 > 0)
        # Conv2
        h1_pad = np.pad(h1, ((0, 0), (1, 1), (0, 0)), mode='constant')
        for co in range(C2):
            for ci in range(C1):
                for k in range(K):
                    grads[2][co, ci, k] += np.sum(grad_h2[:, :, co] * h1_pad[:, k:k + d, ci]) + L2 * W2[co, ci, k]
        grads[3] += grad_h2.sum(axis=(0, 1))
        grad_h1_pad = np.zeros_like(h1_pad)
        for co in range(C2):
            for ci in range(C1):
                for k in range(K):
                    grad_h1_pad[:, k:k + d, ci] += grad_h2[:, :, co] * W2[co, ci, k]
        grad_h1 = grad_h1_pad[:, 1:-1, :]  # remove pad
        # ReLU1
        grad_h1 *= (h1 > 0)
        # Conv1
        xb_pad = np.pad(xb, ((0, 0), (1, 1)), mode='constant')
        for ci in range(C1):
            for k in range(K):
                grads[0][ci, 0, k] += np.sum(grad_h1[:, :, ci] * xb_pad[:, k:k + d]) + L2 * W1[ci, 0, k]
        grads[1] += grad_h1.sum(axis=(0, 1))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = Xn[idx], y[idx]
            grads = [np.zeros_like(p) for p in params]
            logits, acts = forward(xb)
            backward(xb, yy, logits, acts, grads)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, C1, C2, C, K
    hdr = struct.pack("<6i", 0x434E4E31, d, C1, C2, C, K)
    out = bytearray()
    out += hdr
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: Norm -> Conv1d(8,k=3,pad=1) -> ReLU -> Conv1d(16,k=3,pad=1) -> ReLU -> GAP -> Linear(2) */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C1 = hd[2], C2 = hd[3], C = hd[4], K = hd[5];
    if (d != 64 || C1 != 8 || C2 != 16 || C != 2 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24L + 4L * (2L * d + C1 * K + C1 + C2 * C1 * K + C2 + C * C2 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 6);
    const float *sd = mu + d;
    const float *W1 = sd + d;                    // [C1, 1, K]
    const float *b1 = W1 + C1 * K;
    const float *W2 = b1 + C1;                   // [C2, C1, K]
    const float *b2 = W2 + C2 * C1 * K;
    const float *W3 = b2 + C2;                   // [C, C2]
    const float *b3 = W3 + C * C2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h1 = malloc(d * C1 * sizeof(float));
    float *h2 = malloc(d * C2 * sizeof(float));
    float *gap = malloc(C2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1: pad=1, kernel=3, in=1, out=C1
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C1; c++) {
                float acc = b1[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    float v = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += v * W1[(c * K) + kk];
                }
                h1[t * C1 + c] = acc > 0 ? acc : 0.0f;
            }
        }

        // Conv2: pad=1, kernel=3, in=C1, out=C2
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C2; c++) {
                float acc = b2[c];
                for (int ci = 0; ci < C1; ci++) {
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t + kk - 1;
                        float v = (idx >= 0 && idx < d) ? h1[idx * C1 + ci] : 0.0f;
                        acc += v * W2[((c * C1 + ci) * K) + kk];
                    }
                }
                h2[t * C2 + c] = acc > 0 ? acc : 0.0f;
            }
        }

        // Global Average Pool
        for (int c = 0; c < C2; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += h2[t * C2 + c];
            gap[c] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b3[c];
            for (int c2 = 0; c2 < C2; c2++) acc += gap[c2] * W3[c * C2 + c2];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```