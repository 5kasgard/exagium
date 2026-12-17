```hypothesis
Family: label-conv1d — a 1-layer 1D CNN (16 filters, kernel 7, global average pooling + linear head) on per-position z-scored bytes. The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions detect better than position-wise linear models. If dev accuracy ≤ label-linear, the CNN capacity or receptive field is insufficient for these anomaly types.
```
```python
import json, math, struct, sys

import numpy as np

F, K, SEED = 16, 7, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100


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

    # Fixed per-position normalization (computed on full train set)
    mean = X.mean(axis=0).astype(np.float32)
    std = (X.std(axis=0) + 1e-8).astype(np.float32)
    Xn = ((X - mean) / std).astype(np.float32)          # (n, 64)
    Xp = np.pad(Xn, ((0, 0), (3, 3)), mode="constant")  # (n, 70)

    # He init for ReLU
    W = (rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K))).astype(np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.zeros_like(b), np.zeros_like(b)

    n = Xn.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (b, 64)
            xbp = Xp[idx]         # (b, 70)
            yb = y[idx]
            bsz = len(yb)

            # Forward: conv -> ReLU -> global avg pool -> linear
            y_conv = np.zeros((bsz, 64, F), np.float32)
            for f in range(F):
                for k in range(K):
                    y_conv[:, :, f] += xbp[:, k:k + 64] * W[f, k]
            h = np.maximum(y_conv, 0)
            p = h.mean(axis=1)                     # (bsz, F)
            logits = p @ V + b                      # (bsz, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = (probs / bsz).astype(np.float32)   # (bsz, C)

            # Backward
            dV = p.T @ dlogits + L2 * V             # (F, C)
            db = dlogits.sum(axis=0)                # (C,)
            dp = dlogits @ V.T                      # (bsz, F)
            dh = dp[:, None, :] / 64.0              # (bsz, 1, F)
            dy = dh * (y_conv > 0)                  # (bsz, 64, F)

            dW = np.zeros_like(W)
            for f in range(F):
                for k in range(K):
                    dW[f, k] = np.sum(xbp[:, k:k + 64] * dy[:, :, f])
            dW += L2 * W

            # Adam update
            t += 1
            for param, grad, m, v in [(W, dW, mW, vW), (V, dV, mV, vV), (b, db, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, F, K, C, mean[d], std[d], W[F*K], V[F*C], b[C]
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (d != 64 || F != 16 || K != 7 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *V    = W + (long)F * K;
    const float *b    = V + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], xp[70], pooled[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize + pad
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        xp[0] = xp[1] = xp[2] = 0.0f;
        memcpy(xp + 3, xn, 64 * sizeof(float));
        xp[67] = xp[68] = xp[69] = 0.0f;

        // Conv + ReLU + global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) {
                float val = 0.0f;
                for (int kk = 0; kk < K; kk++) val += xp[t + kk] * W[f * K + kk];
                if (val > 0.0f) sum += val;
            }
            pooled[f] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float val = b[c];
            for (int f = 0; f < F; f++) val += pooled[f] * V[f * C + c];
            logits[c] = val;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```