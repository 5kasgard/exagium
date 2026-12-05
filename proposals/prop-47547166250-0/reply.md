```hypothesis
Family: label-proto (prototype-based classifier). Optdigits digits have distinct intra-class writing styles; a small set of learned prototypes per class (3-5) captures this variation better than a single linear separator. Inference computes squared Euclidean distances to all prototypes (C*P ≤ 50) followed by a linear layer, yielding ~2k FLOPs/item. If dev accuracy < 0.961 (label-linear), the prototype representation is insufficient for this task.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
P_CANDIDATES = [2, 3, 4, 5]  # prototypes per class

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, rng, max_iter=100):
    n = X.shape[0]
    idx = rng.choice(n, K, replace=False)
    centroids = X[idx].copy()
    for _ in range(max_iter):
        dists = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        assign = dists.argmin(axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, dtype=int)
        for i in range(n):
            c = assign[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
            else:
                new_centroids[k] = X[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def train_lr(Z, y, C, rng):
    n, K = Z.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Split tuning (last 20%)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_P, best_acc = 3, -1.0
    for P in P_CANDIDATES:
        K = C * P
        # Learn prototypes per class on training split
        protos = np.zeros((K, d), dtype=np.float32)
        for c in range(C):
            Xc = X_train[y_train == c]
            if len(Xc) == 0:
                protos[c*P:(c+1)*P] = 0
                continue
            protos[c*P:(c+1)*P] = kmeans(Xc, P, rng)
        # Compute distance features
        def dist_feats(Xsub):
            x2 = (Xsub ** 2).sum(axis=1, keepdims=True)
            p2 = (protos ** 2).sum(axis=1)
            xp = Xsub @ protos.T
            return x2 + p2 - 2 * xp
        Z_train = dist_feats(X_train)
        Z_tune = dist_feats(X_tune)
        W, b = train_lr(Z_train, y_train, C, np.random.default_rng(SEED))
        # Evaluate
        S = Z_tune @ W + b
        pred = S.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_P = acc, P

    # Retrain on full data with best_P
    P = best_P
    K = C * P
    protos = np.zeros((K, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) > 0:
            protos[c*P:(c+1)*P] = kmeans(Xc, P, rng)
    Z = ((X ** 2).sum(axis=1, keepdims=True) + (protos ** 2).sum(axis=1) - 2 * (X @ protos.T)).astype(np.float32)
    W, b = train_lr(Z, y, C, rng)
    p_norm2 = (protos ** 2).sum(axis=1).astype(np.float32)

    # Write weights: magic, d, P, C, K; protos[K][d]; p_norm2[K]; W[K][C]; b[C]
    magic = 0x544F5250  # 'PROT' little-endian
    out = struct.pack("<5i", magic, d, P, C, K)
    out += protos.astype("<f4").tobytes()
    out += p_norm2.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3], K = hd[4];
    if (C < 1 || C > 256 || P < 1 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L + 4L * ((long)K * d + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *protos = (const float *)(hd + 5);
    const float *p_norm2 = protos + (long)K * d;
    const float *W = p_norm2 + K;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    float *x_f = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float x2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            x_f[j] = v;
            x2 += v * v;
        }
        for (int p = 0; p < K; p++) {
            float dp = 0.0f;
            const float *pr = protos + (long)p * d;
            for (int j = 0; j < d; j++) dp += x_f[j] * pr[j];
            dist[p] = x2 + p_norm2[p] - 2.0f * dp;
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int p = 0; p < K; p++) {
            float dp = dist[p];
            const float *wp = W + (long)p * C;
            for (int c = 0; c < C; c++) scores[c] += dp * wp[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```