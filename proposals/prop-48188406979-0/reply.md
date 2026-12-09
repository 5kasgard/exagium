```hypothesis
Family: label-tinycnn (tiny CNN with global average pooling).
Why: 8x8 digit images have spatial structure (strokes, loops) that linear models ignore. A few 3x3 learned filters capture local patterns (edges, corners) shared across positions; global average pooling gives translation invariance. With K=16 filters (~300 params), it should beat linear (0.961) approaching MLP (0.977) at similar inference cost (~5k ops vs linear's 640).
Failure mode: If accuracy < 0.965 or inference > 15k Ir/item, the spatial inductive bias doesn't help enough for this tiny dataset.
```

```python
import json, math, struct, sys

import numpy as np

K = 16
LR = 0.05
MOMENTUM = 0.9
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, 64).astype(np.float32) / 16.0
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    assert C == 10

    X_img = X.reshape(n, 8, 8)
    rng = np.random.default_rng(SEED)

    fan_in = 9
    filters = rng.normal(0, math.sqrt(2.0 / fan_in), size=(K, 3, 3)).astype(np.float32)
    classifier = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    v_filters = np.zeros_like(filters)
    v_classifier = np.zeros_like(classifier)
    v_bias = np.zeros_like(bias)

    for _ in range(EPOCHS):
        perm = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = perm[start:start + BATCH]
            batch_x = X_img[idx]
            batch_y = y[idx]
            b = len(idx)

            conv = np.zeros((b, 6, 6, K), dtype=np.float32)
            for k in range(K):
                f = filters[k]
                for i in range(6):
                    for j in range(6):
                        patch = batch_x[:, i:i + 3, j:j + 3]
                        conv[:, i, j, k] = np.sum(patch * f, axis=(1, 2))

            conv_relu = np.maximum(conv, 0)
            pooled = np.mean(conv_relu, axis=(1, 2))
            scores = pooled @ classifier + bias

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = probs.copy()
            grad_scores[np.arange(b), batch_y] -= 1.0
            grad_scores /= b

            grad_bias = grad_scores.sum(axis=0)
            grad_classifier = pooled.T @ grad_scores
            grad_pooled = grad_scores @ classifier.T

            grad_conv_relu = grad_pooled[:, None, None, :] / 36.0
            grad_conv = grad_conv_relu * (conv > 0)

            grad_filters = np.zeros_like(filters)
            for k in range(K):
                for i in range(6):
                    for j in range(6):
                        patch = batch_x[:, i:i + 3, j:j + 3]
                        g = grad_conv[:, i, j, k:k + 1]
                        grad_filters[k] += np.sum(patch * g[:, :, None, None], axis=0)

            grad_filters += L2 * filters
            grad_classifier += L2 * classifier

            v_filters = MOMENTUM * v_filters + grad_filters
            v_classifier = MOMENTUM * v_classifier + grad_classifier
            v_bias = MOMENTUM * v_bias + grad_bias

            filters -= LR * v_filters
            classifier -= LR * v_classifier
            bias -= LR * v_bias

    out = struct.pack("<4i", 0x434E4E31, 64, K, C)
    out += filters.astype("<f4").tobytes()
    out += classifier.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K <= 0 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (K * 3 * 3 + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *filters = (const float *)(hd + 4);
    const float *classifier = filters + K * 3 * 3;
    const float *bias = classifier + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[256];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float img[8][8];
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                img[r][c] = xi[r * 8 + c] / 16.0f;
            }
        }

        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            const float *flt = filters + f * 9;
            for (int r = 0; r < 6; r++) {
                for (int c = 0; c < 6; c++) {
                    float conv = 0.0f;
                    for (int dr = 0; dr < 3; dr++) {
                        for (int dc = 0; dc < 3; dc++) {
                            conv += img[r + dr][c + dc] * flt[dr * 3 + dc];
                        }
                    }
                    if (conv > 0.0f) sum += conv;
                }
            }
            pooled[f] = sum / 36.0f;
        }

        for (int c = 0; c < C; c++) {
            float s = bias[c];
            for (int f = 0; f < K; f++) {
                s += pooled[f] * classifier[f * C + c];
            }
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```