```hypothesis
We propose a Generalized Additive Model (GAM) family "label-gam" that treats all 14 features as categorical with 256 possible values, learning a per-value contribution to each class logit. This captures non-linear effects for ordinal features without manual binning, and is extremely fast at inference (14 additions per class). With proper L2 regularization and Adam optimization, it should match or exceed label-gbdt's accuracy (0.8664) at a fraction of the inference cost (target <1000 instructions/item). If dev accuracy is below 0.86 or instructions/item exceed 2000, the hypothesis fails.
```

```python
"""Generalized Additive Model (GAM) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Each feature (ordinal or categorical) gets a lookup table of 256 float32 weights per class.
Logits = bias + sum_j W[j, x_j, c]. Trained with Adam, L2, cross-entropy.
Exported: int32 magic 0x47414D31, d, H=0, C; float32 W[d][256][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x47414D31  # 'GAM1'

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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Weight tensor: d x 256 x C
    W = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (bs, d)
            yb = y[idx]          # (bs,)
            bs = len(yb)

            # Compute logits: (bs, C)
            logits = bias.copy()
            # Vectorized gathering: W[xb] would be (bs, d, C) but we need sum over d.
            # Use advanced indexing: for each feature j, add W[j, xb[:, j], :]
            for j in range(d):
                logits += W[j, xb[:, j], :]

            # Softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad = probs / bs  # (bs, C)

            # Gradients for W and bias
            grad_W = np.zeros_like(W)
            grad_bias = grad.sum(axis=0).astype(np.float32)

            # Accumulate per-feature gradients
            for j in range(d):
                # For each sample, grad[sample] contributes to W[j, xb[sample, j], :]
                # We can use np.add.at for unsorted indices
                np.add.at(grad_W[j], xb[:, j], grad)

            grad_W += L2 * W
            grad_bias += L2 * bias

            t += 1
            # Adam update
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * (grad_W * grad_W)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            mb = beta1 * mb + (1 - beta1) * grad_bias
            vb = beta2 * vb + (1 - beta2) * (grad_bias * grad_bias)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            bias -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # Write weights.bin
    # Layout: magic, d, H=0, C; then W flattened (d*256*C floats), then bias (C floats)
    flat_W = W.astype('<f4').ravel()
    flat_bias = bias.astype('<f4')
    header = struct.pack("<4i", MAGIC, d, 0, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(flat_W.tobytes())
        f.write(flat_bias.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* GAM inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x47414D31, d, H=0, C; float32 W[d][256][C], bias[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights: H=%d C=%d\n", H, C); return 3; }
    long expected_floats = (long)d * 256 * C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *bias = W + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[256];  // max C=256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```