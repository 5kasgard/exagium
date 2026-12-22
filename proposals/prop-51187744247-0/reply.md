```hypothesis
Family: label-featlinear (fixed feature extraction + linear classifier).
Why: Handcrafted features (2x2 pooling, horizontal/vertical gradients) capture spatial structure of 8x8 digits better than raw pixels, while a linear model on these features remains extremely fast at inference. Expect to beat label-gbdt (0.9791) with far fewer instructions per item.
Failure condition: dev accuracy ≤ 0.9791 or instructions per item ≥ 41743.
```

```python
"""label-featlinear: fixed feature extraction (pooling, gradients) + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 200
EPS = 1e-6

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    # scale to [0,1]
    Xf = X.astype(np.float32) / 16.0
    feats = []
    # 1. original 64 pixels
    feats.append(Xf)
    # 2. 4x4 average pooling (2x2 blocks)
    pool = Xf.reshape(n, 4, 2, 4, 2).mean(axis=(2,4))  # (n,4,4)
    feats.append(pool.reshape(n, 16))
    # 3. horizontal gradients (8 rows, 7 diffs)
    hgrad = Xf[:, :, None].reshape(n, 8, 8)
    hgrad = hgrad[:, :, 1:] - hgrad[:, :, :-1]  # (n,8,7)
    feats.append(hgrad.reshape(n, 56))
    # 4. vertical gradients (7 diffs, 8 cols)
    vgrad = hgrad  # reuse shape? Actually vertical: diff along rows
    vgrad = Xf.reshape(n, 8, 8)
    vgrad = vgrad[:, 1:, :] - vgrad[:, :-1, :]  # (n,7,8)
    feats.append(vgrad.reshape(n, 56))
    return np.concatenate(feats, axis=1)  # (n, 192)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # feature extraction
    Z = extract_features(X)  # (n, 192)
    d = Z.shape[1]

    # normalize features using training statistics
    mean = Z.mean(axis=0)
    std = Z.std(axis=0) + EPS
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    # magic "FEAT" = 0x54414546? Actually little-endian: 'F','E','A','T' -> 0x54414546
    magic = 0x54414546  # 'FEAT'
    out = struct.pack("<4i", magic, d, C, 0)  # last 0 reserved
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-featlinear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: one byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54414546) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (d != 192 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        // 1. original 64 pixels (scaled)
        for (int p = 0; p < 64; p++) feat[p] = xi[p] / 16.0f;
        // 2. 4x4 average pooling (2x2 blocks)
        int idx = 64;
        for (int br = 0; br < 4; br++) {
            for (int bc = 0; bc < 4; bc++) {
                float sum = 0.0f;
                for (int dr = 0; dr < 2; dr++) {
                    for (int dc = 0; dc < 2; dc++) {
                        int r = br * 2 + dr;
                        int c = bc * 2 + dc;
                        sum += xi[r * 8 + c] / 16.0f;
                    }
                }
                feat[idx++] = sum / 4.0f;
            }
        }
        // 3. horizontal gradients (8 rows, 7 diffs)
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                float a = xi[r * 8 + c] / 16.0f;
                float b = xi[r * 8 + c + 1] / 16.0f;
                feat[idx++] = b - a;
            }
        }
        // 4. vertical gradients (7 diffs, 8 cols)
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                float a = xi[r * 8 + c] / 16.0f;
                float b = xi[(r + 1) * 8 + c] / 16.0f;
                feat[idx++] = b - a;
            }
        }
        if (idx != d) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        // normalize
        for (int j = 0; j < d; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float f = feat[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += f * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```