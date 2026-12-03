```hypothesis
Family: label-proto (Prototype Classifier). Learns 3 prototypes per digit class (30 total) in normalized pixel space;
classifies by nearest prototype (Euclidean distance). Why: Optdigits pixels are spatially structured ordinal features;
prototypes capture stroke templates per class, giving non-linear boundaries with only 30*64=1920 float32 weights (~8 KB)
and ~4k FLOPs/item (fast). Fails if dev accuracy <= 0.9613 (label-linear) or inference cost >> label-linear.
```

```python
"""label-proto: Prototype classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Learns P prototypes per class in normalized feature space. Adam on softmax(-dist^2).
Weights: magic 0x544F5250, d, P, C; float32 mean[d], std[d]; float32 proto[C][P][d]."""
import json, math, struct, sys

import numpy as np

P = 3                 # prototypes per class
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_plusplus(X, k, rng):
    """X: (n, d), return (k, d) centroids."""
    n, d = X.shape
    centroids = np.empty((k, d), dtype=X.dtype)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = ((X[:, None, :] - centroids[:i][None, :, :]) ** 2).sum(axis=2).min(axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    K = C * P
    rng = np.random.default_rng(SEED)

    # Normalize features
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Xn = (X - mean) / std

    # Initialize prototypes per class with k-means++
    proto = np.empty((K, d), dtype=np.float32)
    for c in range(C):
        Xc = Xn[y == c]
        if len(Xc) == 0:
            proto[c*P:(c+1)*P] = rng.normal(0, 0.1, (P, d)).astype(np.float32)
        else:
            proto[c*P:(c+1)*P] = kmeans_plusplus(Xc, P, rng)

    # Adam state
    m = np.zeros_like(proto)
    v = np.zeros_like(proto)
    t = 0
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    proto_class = np.repeat(np.arange(C), P)  # (K,)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]          # (B, d)
            yb = y[idx]           # (B,)
            B = xb.shape[0]

            # Distances: (B, K)
            diff = xb[:, None, :] - proto[None, :, :]   # (B, K, d)
            dist2 = (diff ** 2).sum(axis=2)             # (B, K)
            logits = -dist2                             # (B, K)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # (B, K)

            # Target: 1 for prototypes of correct class, 0 else
            target = (proto_class[None, :] == yb[:, None]).astype(np.float32)  # (B, K)
            grad_logits = (probs - target) / B  # (B, K)

            # Gradient wrt prototypes: dL/dproto = sum_b grad_logits[b,k] * 2 * (proto[k] - xb[b])
            # = 2 * (proto * grad_logits.sum(0)[:,None] - (grad_logits.T @ xb))
            grad_proto = 2.0 * (proto * grad_logits.sum(axis=0)[:, None] - grad_logits.T @ xb)  # (K, d)
            grad_proto += L2 * proto

            t += 1
            m = 0.9 * m + 0.1 * grad_proto
            v = 0.999 * v + 0.001 * grad_proto * grad_proto
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            proto -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, P, C
    out = struct.pack("<4i", 0x544F5250, d, P, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += proto.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Weights: magic 0x544F5250, d, P, C; mean[d], std[d], proto[C][P][d] (all float32).
 * Each input record: d bytes. Output: 1 byte class (nearest prototype). */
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], P = (int)hd[2], C = (int)hd[3];
    int K = C * P;
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;  // [K][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *dist2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Compute squared distances to all prototypes
        for (int p = 0; p < K; p++) {
            float sum = 0.0f;
            const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - pr[j];
                sum += diff * diff;
            }
            dist2[p] = sum;
        }

        // Find nearest prototype
        int best_p = 0;
        for (int p = 1; p < K; p++) {
            if (dist2[p] < dist2[best_p]) best_p = p;
        }
        unsigned char best_class = (unsigned char)(best_p / P);
        put_rec(stdout, &best_class, 1);
    }

    free(xn);
    free(dist2);
    return 0;
}
```