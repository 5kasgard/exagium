```hypothesis
Family: label-fm (Factorization Machine, degree-2, multi-class).
Why: Optdigits pixels have strong pairwise spatial correlations (strokes, curves). A degree-2 FM captures all pairwise interactions with only O(k*d*C) parameters (k=latent dim). With k=4, d=64, C=10 this is ~3.2K params — far fewer than full quadratic (20K) and only ~5x label-linear's 640. Inference is ~3200 multiply-adds/item (vs 640 for linear), still very fast. The FM's factorised interaction term (sum_f (v_f^T x)^2) models pixel co-activations crucial for digit shapes.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-fm: Factorization Machine (degree-2) for multi-class label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x464D3231 ('FM21'), int32 d, int32 k, int32 C
  float32 W[d*C]           # linear weights per class (row-major: C rows, d cols)
  float32 V[d*k*C]         # factor weights per class (row-major: C blocks of d*k)
  float32 b[C]             # biases per class
"""
import json, math, struct, sys

import numpy as np

K = 4                 # latent dimension for pairwise interactions
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Normalize inputs to [0,1] for better optimization
    Xf = X.astype(np.float32) / 16.0

    rng = np.random.default_rng(SEED)
    # Xavier initialization
    W = (rng.normal(0, math.sqrt(2.0 / d), (C, d))).astype(np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / d), (C, d, K))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]           # (B, d)
            yy = y[idx]           # (B,)

            # Forward: scores = x W^T + sum_k (x V_k)^2 + b
            # xW: (B, C)
            xW = x @ W.T
            # xV: (B, C, K) -> sum over K of squares
            xV = np.einsum('bd,cdk->bck', x, V)   # (B, C, K)
            inter = np.sum(xV * xV, axis=2)       # (B, C)
            scores = xW + inter + b                # (B, C)

            # Softmax cross-entropy gradient
            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)                       # (B, C) gradient wrt scores

            # Gradients
            # dL/dW = probs^T @ x  + L2*W   (C, d)
            gW = probs.T @ x + L2 * W
            # dL/db = sum(probs, axis=0)    (C,)
            gb = np.sum(probs, axis=0)
            # dL/dV = 2 * sum_b (probs_bc * xV_bck * x_bd) + L2*V
            # probs: (B,C), xV: (B,C,K), x: (B,d) -> (C,d,K)
            gV = 2.0 * np.einsum('bc,bck,bd->cdk', probs, xV, x) + L2 * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # Adam update for W
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            # Adam update for V
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

            # Adam update for b
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # Pack weights: magic, d, k, C; then W (C*d), V (C*d*K), b (C)
    magic = 0x464D3231  # 'FM21'
    out = struct.pack("<4i", magic, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Factorization Machine degree-2 multi-class.
 * Weights format (little-endian):
 *   int32 magic=0x464D3231, int32 d, int32 k, int32 C
 *   float32 W[C*d]          # linear weights (row-major: C rows, d cols)
 *   float32 V[C*d*k]        # factor weights (row-major: C blocks of d*k)
 *   float32 b[C]            # biases
 * Input record: d bytes (pixel counts 0..16). Output: 1 byte class index.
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d + (long)C * d * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)C * d;
    const float *b = V + (long)C * d * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers for scores and intermediate xV
    float *scores = malloc(sizeof(float) * C);
    float *xV = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize scores with biases
        for (int c = 0; c < C; c++) scores[c] = b[c];

        // Compute xV[c][f] = sum_j xi[j] * V[c][j][f] / 16.0
        // and linear term sum_j xi[j] * W[c][j] / 16.0
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) xV[c * K + f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            float xval = xi[j] / 16.0f;
            for (int c = 0; c < C; c++) {
                scores[c] += xval * W[c * d + j];
                for (int f = 0; f < K; f++) {
                    xV[c * K + f] += xval * V[(c * d + j) * K + f];
                }
            }
        }
        // Add interaction terms: sum_f xV^2
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float v = xV[c * K + f];
                inter += v * v;
            }
            scores[c] += inter;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```