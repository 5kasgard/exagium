```hypothesis
Family: label-tinycnn (1D CNN with 8 filters, kernel 3, global max pooling, linear head).
Why: Anomalies (spikes, level shifts, frequency changes) create local temporal patterns that convolutions detect better than per-byte linear models. The model has ~50 parameters, so inference cost is only ~1.5k FLOPs/item, similar to label-linear.
Failure sign: If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x label-linear.
```

```python
"""label-tinycnn: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
F = 8          # number of filters
K = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x54434E31  # "TCN1"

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
    assert d == 64 and C == 2

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization statistics (on all training data)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Normalize
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv: He init for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear: Xavier init
    linear_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)
            b = x.shape[0]

            # Forward
            # Conv valid: (b, d-K+1, F)
            conv_out = np.zeros((b, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k + d - K + 1] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling + argmax indices
            pool_out = relu_out.max(axis=1)          # (b, F)
            pool_argmax = relu_out.argmax(axis=1)    # (b, F)
            # Linear
            logits = pool_out @ linear_w + linear_b  # (b, C)
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b

            # Backward
            # Linear
            dlinear_w = pool_out.T @ dlogits + L2 * linear_w
            dlinear_b = dlogits.sum(axis=0)
            dpool = dlogits @ linear_w.T              # (b, F)

            # Max pooling backward: scatter dpool to positions of max
            drelu = np.zeros_like(relu_out)
            for f in range(F):
                drelu[np.arange(b), pool_argmax[:, f], f] = dpool[:, f]

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # Conv backward
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(F):
                dconv_b[f] = dconv[:, :, f].sum()
                for k in range(K):
                    dconv_w[f, k] = (x[:, k:k + d - K + 1] * dconv[:, :, f]).sum()
            dconv_w += L2 * conv_w

            grads = [dconv_w, dconv_b, dlinear_w, dlinear_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights.bin
    # Header: magic, d, F, K, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    # Floats: mean[d], std[d], conv_w[F*K], conv_b[F], linear_w[F*C], linear_b[C]
    floats = np.concatenate([
        mean, std,
        conv_w.ravel(), conv_b,
        linear_w.ravel(), linear_b
    ]).astype("<f4")
    out = header + floats.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long num_floats = 2L * d + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + 4 * num_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *fp = (float *)(wb + 20);
    float *mean = fp; fp += d;
    float *std  = fp; fp += d;
    float *conv_w = fp; fp += F * K;
    float *conv_b = fp; fp += F;
    float *linear_w = fp; fp += F * C;
    float *linear_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];

        // Conv valid + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += x_norm[t + kk] * conv_w[f * K + kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f]; // t=0
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * linear_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```