```hypothesis
Family: label-factmlp (Factorized MLP with per-byte lookup tables). A two-layer MLP where the first weight matrix is factorized as U @ V^T with rank r << min(d, W), enabling non-linear feature interactions at near-linear inference cost. The per-position per-value lookup table for U (d x 256 x r) captures pixel-specific embeddings; V (r x W) mixes them into W hidden units; ReLU + output layer (W x C) gives non-linear decision boundaries. For optdigits (d=64, C=10), r=4, W=16 yields ~496 ops/item vs label-linear's 640, with 257KB weights vs 640KB. Expected dev accuracy >0.97 (beating label-linear's 0.9613) at lower CPU cost. Failure: accuracy <=0.965 or Ir/item >=6000.
```
```python
"""Factorized MLP (label-factmlp): per-byte embedding table U[d][256][r], mixed by V[r][W],
ReLU, then output W2[W][C]. Exported as flat tables for fast inference.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys

import numpy as np

R = 4          # factorization rank
W = 16         # hidden width
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54434146  # 'FACT' little-endian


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    U = (rng.normal(0, 0.01, (d, 256, R))).astype(np.float32)      # (d, 256, R)
    V = (rng.uniform(-1, 1, (R, W)) * math.sqrt(6.0 / (R + W))).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    W2 = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / (W + C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [U, V, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute one-hot targets for speed
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb, yb_oh = X[idx], y[idx], y_onehot[idx]
            bs = len(idx)

            # Forward
            h0 = np.zeros((bs, R), np.float32)
            for j in range(d):
                h0 += U[j, xb[:, j], :]          # (bs, R)
            h1 = h0 @ V + b1                      # (bs, W)
            h1_relu = np.maximum(h1, 0)
            logits = h1_relu @ W2 + b2            # (bs, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = (probs - yb_oh) / bs        # (bs, C)

            # Backward
            dW2 = h1_relu.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh1_relu = dlogits @ W2.T
            dh1 = dh1_relu * (h1 > 0)
            db1 = dh1.sum(axis=0)
            dV = h0.T @ dh1 + L2 * V
            dh0 = dh1 @ V.T                       # (bs, R)

            dU = np.zeros_like(U)
            for j in range(d):
                # scatter-add: dU[j, xb[:,j], :] += dh0
                np.add.at(dU[j], xb[:, j], dh0)
            dU = dU / bs + L2 * U

            grads = [dU, dV, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, R, W, C; then U (d*256*R), V (R*W), b1 (W), W2 (W*C), b2 (C)
    out = struct.pack("<5i", MAGIC, d, R, W, C)
    out += U.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorized MLP (label-factmlp) for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x54434146) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], R = hd[2], W = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1 || R < 1 || W < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * R + (long)R * W + W + (long)W * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *U = (const float *)(hd + 5);
    const float *V = U + (long)d * 256 * R;
    const float *b1 = V + (long)R * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)W * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h0 = (float *)malloc(sizeof(float) * R);
    float *h1 = (float *)malloc(sizeof(float) * W);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h0, 0, sizeof(float) * R);
        for (int j = 0; j < d; j++) {
            const float *u = U + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) h0[r] += u[r];
        }

        for (int w = 0; w < W; w++) h1[w] = b1[w];
        for (int r = 0; r < R; r++) {
            float hr = h0[r];
            const float *v = V + (long)r * W;
            for (int w = 0; w < W; w++) h1[w] += hr * v[w];
        }
        for (int w = 0; w < W; w++) if (h1[w] < 0.0f) h1[w] = 0.0f;

        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int w = 0; w < W; w++) {
            float hw = h1[w];
            const float *w2 = W2 + (long)w * C;
            for (int c = 0; c < C; c++) scores[c] += hw * w2[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```