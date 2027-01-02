```hypothesis
Family: label-anchor (anchor-based RBF network). Learn 8 k-means anchors per class (80 total) on z-scored pixels, then train multinomial logistic regression on squared distances to anchors. Exploits class-conditional clusters in 8x8 digit space; inference is ~5120 FLOPs for distances + 800 for linear layer, far cheaper than GBRT (41k Ir/item). Expected >0.98 accuracy. Failure if anchors poorly cover intra-class variation or linear separator on distances insufficient.
```
```python
import json, math, struct, sys
import numpy as np

K_PER_CLASS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    centroids = np.zeros((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx].astype(np.float32)
    for k in range(1, K):
        diffs = X[:, None, :] - centroids[:k][None, :, :]
        dists = np.min(np.sum(diffs**2, axis=2), axis=1)
        probs = dists / (dists.sum() + 1e-12)
        idx = rng.choice(n, p=probs)
        centroids[k] = X[idx].astype(np.float32)
    for _ in range(max_iter):
        diffs = X[:, None, :] - centroids[None, :, :]
        dists = np.sum(diffs**2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            new_centroids[labels[i]] += X[i]
            counts[labels[i]] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
            else:
                new_centroids[k] = X[rng.integers(n)].astype(np.float32)
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    
    # Z-score per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X - mu) / sd).astype(np.float32)
    
    # Per-class k-means
    anchors_list = []
    for c in range(C):
        Xc = Xz[y == c]
        if len(Xc) == 0:
            anchors_list.append(rng.uniform(-1, 1, (K_PER_CLASS, d)).astype(np.float32))
        else:
            anchors_list.append(kmeans(Xc, K_PER_CLASS, rng))
    anchors = np.vstack(anchors_list)  # (K*C, d)
    n_anchors = anchors.shape[0]
    
    # Distance features
    n = Xz.shape[0]
    Z = np.zeros((n, n_anchors), dtype=np.float32)
    for i in range(n):
        diffs = Xz[i] - anchors
        Z[i] = np.sum(diffs**2, axis=1)
    
    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (n_anchors, C)) * math.sqrt(6.0 / n_anchors)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(m), yy] -= 1.0
            P /= m
            grad_W = (z.T @ P).astype(np.float32) + L2 * W
            grad_b = P.sum(axis=0).astype(np.float32)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m_adam, v = state[i]
                m_adam *= 0.9; m_adam += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m_adam / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Pack weights
    magic = 0x48434E41  # "ANCH"
    header = struct.pack("<5i", magic, d, K_PER_CLASS, C, n_anchors)
    out = header + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += anchors.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x48434E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3], n_anchors = hd[4];
    if (d != 64 || C != 10 || K != 8 || n_anchors != 80) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L*d*2 + 4L*n_anchors*d + 4L*n_anchors*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    float *mean = (float *)(hd + 5);
    float *sd = mean + d;
    float *anchors = sd + d;
    float *W = anchors + (long)n_anchors * d;
    float *b = W + (long)n_anchors * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = malloc(d * sizeof(float));
    float *dists = malloc(n_anchors * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mean[j]) / sd[j];
        for (int a = 0; a < n_anchors; a++) {
            float sum = 0.0f;
            const float *anc = anchors + (long)a * d;
            for (int j = 0; j < d; j++) {
                float diff = xz[j] - anc[j];
                sum += diff * diff;
            }
            dists[a] = sum;
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int a = 0; a < n_anchors; a++) {
            float da = dists[a];
            for (int c = 0; c < C; c++) scores[c] += da * W[(long)a * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```