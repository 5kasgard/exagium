```hypothesis
Family: label-proto (prototype-based classifier with learned per-class prototypes).
Why: Optdigits exhibits multiple writing styles per digit; a small set of prototypes per class captures intra-class variation better than a single linear boundary. Euclidean distance with per-pixel lookup tables yields fast inference (≈2k adds/item) and should surpass linear accuracy.
Failure: If dev accuracy ≤ 0.9613 (label-linear), the prototype approach does not justify its extra compute.
```

```python
"""label-proto: prototype classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Learns P prototypes per class (default P=3) by minimizing cross-entropy on
softmin distances. Exports per-prototype per-pixel squared-distance lookup tables.
Format: int32 magic 0x50524F31, d, C, P; float32 table[P*C][d][256]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (can be tuned on last 20% of train)
P_CANDIDATES = [2, 3, 4]
SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 30
EPOCHS_FULL = 100
SAMPLES = 600000
MAGIC = 0x50524F31  # 'PRO1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def logsumexp(x, axis=1):
    m = np.max(x, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))

def train_proto(X, y, C, P, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    n, d = X.shape
    K = P * C
    # Initialize prototypes: class means + noise
    proto = np.zeros((K, d), np.float32)
    for c in range(C):
        mask = (y == c)
        if np.any(mask):
            mean = X[mask].mean(axis=0).astype(np.float32)
        else:
            mean = np.zeros(d, np.float32)
        for p in range(P):
            proto[c * P + p] = mean + rng.normal(0, 0.1, d).astype(np.float32)
    # Adam state
    m = np.zeros_like(proto)
    v = np.zeros_like(proto)
    t = 0
    X_f = X.astype(np.float32)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X_f[idx]          # (B, d)
            yb = y[idx]            # (B,)
            B = xb.shape[0]
            # distances: (B, K)
            diff = xb[:, None, :] - proto[None, :, :]   # (B, K, d)
            dist = np.sum(diff * diff, axis=2)          # (B, K)
            # class logits via logsumexp(-dist) per class
            class_logits = np.zeros((B, C), np.float32)
            for c in range(C):
                class_logits[:, c] = logsumexp(-dist[:, c*P:(c+1)*P], axis=1).squeeze()
            # softmax + cross-entropy gradient
            max_logit = np.max(class_logits, axis=1, keepdims=True)
            exp_logits = np.exp(class_logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B
            # gradient wrt dist
            grad_dist = np.zeros((B, K), np.float32)
            for c in range(C):
                z = -dist[:, c*P:(c+1)*P]
                mz = np.max(z, axis=1, keepdims=True)
                ez = np.exp(z - mz)
                sm = ez / np.sum(ez, axis=1, keepdims=True)   # (B, P)
                grad_dist[:, c*P:(c+1)*P] = -probs[:, c:c+1] * sm
            # gradient wrt prototypes
            # dL/dproto_kj = sum_b grad_dist[b,k] * (-2) * (xb[b,j] - proto[k,j])
            grad_proto = np.zeros_like(proto)
            for k in range(K):
                g = grad_dist[:, k]          # (B,)
                grad_proto[k] = -2.0 * np.sum(g[:, None] * (xb - proto[k]), axis=0)
            grad_proto += l2 * proto
            # Adam update
            t += 1
            m = 0.9 * m + 0.1 * grad_proto
            v = 0.999 * v + 0.001 * grad_proto * grad_proto
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            proto -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return proto

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Tuning split: last 20% in file order
    n_val = n // 5
    idx_train = np.arange(n - n_val)
    idx_val = np.arange(n - n_val, n)
    X_tr, y_tr = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]

    best_P, best_acc = 3, -1.0
    for P in P_CANDIDATES:
        proto = train_proto(X_tr, y_tr, C, P, EPOCHS_TUNE, rng)
        # Evaluate on validation
        K = P * C
        diff = X_val.astype(np.float32)[:, None, :] - proto[None, :, :]
        dist = np.sum(diff * diff, axis=2)
        pred = np.argmin(dist, axis=1) // P
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc, best_P = acc, P

    # Retrain on full data
    proto = train_proto(X, y, C, best_P, EPOCHS_FULL, rng)
    K = best_P * C

    # Build lookup table: table[k][j][v] = (v - proto[k,j])^2
    table = np.zeros((K, d, 256), np.float32)
    for k in range(K):
        for j in range(d):
            pj = proto[k, j]
            table[k, j] = (np.arange(256, dtype=np.float32) - pj) ** 2

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, d, C, best_P)
    out += table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Weights format: int32 magic(0x50524F31), d, C, P; float32 table[P*C][d][256].
 * Each input record is d bytes; output is one byte: class = argmin_prototype / P. */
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
    if (nw < 16 || hd[0] != 0x50524F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    int K = P * C;
    if (C < 1 || C > 256 || P < 1 || d != 64 ||
        nw != 16 + 4L * K * d * 256) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *table = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < K; p++) dist[p] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tp = table + ((long)j * 256 + v) * K;
            for (int p = 0; p < K; p++) dist[p] += tp[p];
        }
        int best = 0;
        for (int p = 1; p < K; p++) if (dist[p] < dist[best]) best = p;
        unsigned char cls = best / P;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```