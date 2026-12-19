```hypothesis
Family: label-conv1d (1D convolution with global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolution detects with weight sharing across positions. The model is tiny (~180 params) and fast.  
Failure: If dev accuracy does not beat label-linear, or if inference cost per item exceeds label-linear.
```
```python
"""label-conv1d: 1D convolution + global max pool + linear for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d(F=8, K=3, ReLU) -> global max pool -> linear(C=2).
Exported as float32: magic 0x434F4E56, d, F, K, C; mean[d], std[d]; conv_W[F][K], conv_b[F]; lin_W[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3  # filters, kernel size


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
    assert d == 64 and C == 2 and card["input"]["types"][0] == "ordinal"

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    n = Z.shape[0]
    # parameters
    conv_W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # forward
            # conv: (bsz, d-K+1, F)
            conv_out = np.zeros((bsz, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += z[:, k:k + d - K + 1] * conv_W[f, k]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)  # ReLU
            # global max pool over time
            pool = h.max(axis=1)  # (bsz, F)
            logits = pool @ lin_W + lin_b  # (bsz, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(bsz), yy] -= 1.0
            grad_logits /= bsz

            # backward
            grad_lin_W = pool.T @ grad_logits + L2 * lin_W
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_W.T  # (bsz, F)

            # max pool gradient: route to argmax positions
            grad_h = np.zeros_like(h)
            argmax_t = h.argmax(axis=1)  # (bsz, F)
            for f in range(F):
                grad_h[np.arange(bsz), argmax_t[:, f], f] = grad_pool[:, f]

            # ReLU gradient
            grad_h[h == 0] = 0

            # conv gradient
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = grad_h.sum(axis=(0, 1))
            for f in range(F):
                for k in range(K):
                    grad_conv_W[f, k] = (z[:, k:k + d - K + 1] * grad_h[:, :, f]).sum() + L2 * conv_W[f, k]

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_W.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = 2L * d + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_W = p; p += (long)F * K;
    const float *conv_b = p; p += F;
    const float *lin_W = p; p += (long)F * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t <= d - K; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += z[t + kk] * conv_W[f * K + kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_W[f * C + c];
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