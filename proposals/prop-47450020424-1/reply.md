```hypothesis
Family: Clustered Linear Mixture (CLM). 16-byte contexts are embedded via a fixed random projection (256→E per position), then clustered into K centroids (k-means). Each cluster owns a multinomial logistic regression expert; inference picks the nearest centroid and uses its expert. This captures non-linear context regions with linear local models, beating Kneser-Ney on structured text while staying extremely fast (no recurrence, just one matrix-vector multiply per item). If dev accuracy ≤ 0.5157 or CPU cost exceeds label-linear by >2×, the hypothesis fails.
```
```python
"""Clustered Linear Mixture (CLM) for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Embeds each byte position with a fixed random table, clusters contexts (k-means),
trains one linear expert per cluster (Adam, L2). Falls back to a global expert for small clusters.
Weights format: magic 0x434C4D01, d, E, K, C; float32 embedding[256*E], centroids[K*d*E],
expert_W[K*d*E*C], expert_b[K*C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
E_CANDIDATES = [4, 8, 16]
K_CANDIDATES = [16, 32, 64]
L2 = 1e-4
LR = 3e-3
BATCH = 64
EPOCHS = 10
MIN_CLUSTER_SAMPLES = 10
KM_ITERS = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def adam_step(params, grads, state, t, lr, l2):
    for i, (p, g) in enumerate(zip(params, grads)):
        g = g + l2 * p
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def train_linear(X, y, C, rng, epochs=EPOCHS):
    """X: (n, dE), y: (n,), returns (W, b) with W:(dE, C), b:(C,)"""
    n, dE = X.shape
    W = (rng.uniform(-1, 1, (dE, C)) * math.sqrt(6.0 / dE)).astype(np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            logits = x @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = x.T @ grad
            gb = grad.sum(0)
            t += 1
            adam_step([W, b], [gW, gb], state, t, LR, L2)
    return W, b


def kmeans(X, K, rng, iters=KM_ITERS):
    """X: (n, dE), returns centroids (K, dE), labels (n,)"""
    n, dE = X.shape
    centroids = X[rng.choice(n, K, replace=False)].copy()
    for _ in range(iters):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        labels = dist2.argmin(axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, np.int32)
        np.add.at(new_centroids, labels, X)
        np.add.at(counts, labels, 1)
        mask = counts > 0
        new_centroids[mask] /= counts[mask, None]
        # reinitialize empty clusters
        empty = ~mask
        if empty.any():
            new_centroids[empty] = X[rng.choice(n, empty.sum(), replace=False)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids, labels


def evaluate(X, y, centroids, expert_W, expert_b, embedding):
    """X: (n, d) uint8, y: (n,)"""
    n, d = X.shape
    K, C = expert_b.shape
    dE = centroids.shape[1]
    # embed
    X_emb = embedding[X].reshape(n, dE)
    # nearest centroid
    diff = X_emb[:, None, :] - centroids[None, :, :]
    dist2 = (diff * diff).sum(axis=2)
    labels = dist2.argmin(axis=1)
    # predict
    correct = 0
    for k in range(K):
        mask = labels == k
        if not mask.any():
            continue
        logits = X_emb[mask] @ expert_W[k] + expert_b[k]
        pred = logits.argmax(axis=1)
        correct += (pred == y[mask]).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load all train data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = len(X_all)
    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    # fixed random embedding per byte value (shared across positions)
    best_acc, best_E, best_K = -1, None, None
    for E in E_CANDIDATES:
        embedding = rng.normal(0, 1, (256, E)).astype(np.float32)
        X_train_emb = embedding[X_train].reshape(-1, d * E)
        X_tune_emb = embedding[X_tune].reshape(-1, d * E)
        for K in K_CANDIDATES:
            centroids, labels = kmeans(X_train_emb, K, rng)
            # train experts on train split
            expert_W = np.zeros((K, d * E, C), np.float32)
            expert_b = np.zeros((K, C), np.float32)
            # global fallback
            W_global, b_global = train_linear(X_train_emb, y_train, C, rng)
            for k in range(K):
                mask = labels == k
                if mask.sum() >= MIN_CLUSTER_SAMPLES:
                    expert_W[k], expert_b[k] = train_linear(X_train_emb[mask], y_train[mask], C, rng)
                else:
                    expert_W[k], expert_b[k] = W_global, b_global
            acc = evaluate(X_tune, y_tune, centroids, expert_W, expert_b, embedding)
            if acc > best_acc:
                best_acc, best_E, best_K = acc, E, K
                print(f"tuning: E={E} K={K} acc={acc:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparameters
    rng = np.random.default_rng(SEED)
    embedding = rng.normal(0, 1, (256, best_E)).astype(np.float32)
    X_all_emb = embedding[X_all].reshape(-1, d * best_E)
    centroids, labels = kmeans(X_all_emb, best_K, rng)
    expert_W = np.zeros((best_K, d * best_E, C), np.float32)
    expert_b = np.zeros((best_K, C), np.float32)
    W_global, b_global = train_linear(X_all_emb, y_all, C, rng)
    for k in range(best_K):
        mask = labels == k
        if mask.sum() >= MIN_CLUSTER_SAMPLES:
            expert_W[k], expert_b[k] = train_linear(X_all_emb[mask], y_all[mask], C, rng)
        else:
            expert_W[k], expert_b[k] = W_global, b_global

    # pack weights
    magic = 0x434C4D01
    hdr = struct.pack("<5i", magic, d, best_E, best_K, C)
    out = hdr
    out += embedding.astype("<f4").tobytes()
    out += centroids.astype("<f4").tobytes()
    out += expert_W.astype("<f4").tobytes()
    out += expert_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Clustered Linear Mixture (CLM) inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=16). Output: one byte class index.
 * Weights layout (little-endian):
 *   int32 magic=0x434C4D01, d, E, K, C
 *   float embedding[256*E]
 *   float centroids[K*d*E]
 *   float expert_W[K*d*E*C]
 *   float expert_b[K*C] */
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
    if (nw < 20 || hd[0] != 0x434C4D01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || E < 1 || K < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long dE = (long)d * E;
    long expected = 20 + 4L * (256L * E + K * dE + K * dE * C + K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *embedding = (const float *)(hd + 5);
    const float *centroids = embedding + 256L * E;
    const float *expert_W = centroids + (long)K * dE;
    const float *expert_b = expert_W + (long)K * dE * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * dE);
    float *dist2 = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            const float *e = embedding + (long)xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // nearest centroid
        for (int c = 0; c < K; c++) {
            const float *cent = centroids + (long)c * dE;
            float sum = 0.0f;
            for (long w = 0; w < dE; w++) {
                float diff = x_emb[w] - cent[w];
                sum += diff * diff;
            }
            dist2[c] = sum;
        }
        int best_cent = 0;
        for (int c = 1; c < K; c++) if (dist2[c] < dist2[best_cent]) best_cent = c;
        // expert logits
        const float *W = expert_W + (long)best_cent * dE * C;
        const float *b = expert_b + (long)best_cent * C;
        memcpy(logits, b, C * sizeof(float));
        for (long w = 0; w < dE; w++) {
            float xw = x_emb[w];
            const float *Ww = W + w * C;
            for (int c = 0; c < C; c++) logits[c] += xw * Ww[c];
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```