```hypothesis
Family: label-ncc (Nearest Centroid Classifier with k centroids per class).
Why: The Adult dataset has mixed ordinal/categorical features; a linear model (label-linear) draws a single hyperplane per class. NCC keeps the same fast per-byte lookup encoding but represents each class by k=3 centroids learned by deterministic k-means on the encoded training vectors. This yields piecewise-linear boundaries that capture non-linearities (e.g., income peaks at mid-age) while inference remains a few dot products per centroid. With k=3 and 2 classes, inference does 6 distance computations per item – still far cheaper than an MLP.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds ~2000 Ir/item, the trade-off is not worthwhile.
```

```python
"""label-ncc: Nearest Centroid Classifier with k centroids per class.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored; categorical -> one-hot over training values (255=unseen).
Trains k-means (k=3) per class on the encoded training vectors.
Exports: magic, d, d_enc, k, C; per-feature params; centroids flat (k*C, d_enc) float32."""
import json, struct, sys, math

import numpy as np

SEED = 1
K = 3          # centroids per class
MAX_ITER = 100 # k-means iterations

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    """X: (n, d) float32. Returns centroids (k, d) float32."""
    n, d = X.shape
    if n <= k:
        # duplicate points if needed
        idx = rng.choice(n, k, replace=True)
        return X[idx].astype(np.float32)
    # k-means++ init (deterministic via rng)
    cents = np.empty((k, d), np.float32)
    cents[0] = X[rng.integers(n)]
    for i in range(1, k):
        # compute squared distances to nearest centroid
        dist2 = np.min(np.sum((X[:, None, :] - cents[:i])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)]
    # Lloyd's algorithm
    for _ in range(MAX_ITER):
        # assign
        diff = X[:, None, :] - cents[None, :, :]   # (n, k, d)
        dist2 = np.sum(diff**2, axis=2)            # (n, k)
        assign = np.argmin(dist2, axis=1)          # (n,)
        # update
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        np.add.at(new_cents, assign, X)
        np.add.at(counts, assign, 1)
        # avoid empty clusters: reinitialize to random point
        empty = counts == 0
        if empty.any():
            new_cents[empty] = X[rng.choice(n, empty.sum())]
        else:
            new_cents /= counts[:, None]
        if np.allclose(new_cents, cents):
            break
        cents = new_cents
    return cents.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build encoding
    enc_params = []  # list of dict per feature
    enc_dims = []
    for j, t in enumerate(types):
        col = X_bytes[:, j]
        if t == "ordinal":
            v = col.astype(np.float64)
            mu, sd = float(v.mean()), float(v.std() or 1.0)
            enc_params.append({"type": 0, "mu": mu, "sd": sd})
            enc_dims.append(1)
        else:
            vals = np.unique(col)
            mapping = np.full(256, 255, dtype=np.uint8)
            mapping[vals] = np.arange(len(vals), dtype=np.uint8)
            enc_params.append({"type": 1, "V": int(len(vals)), "map": mapping})
            enc_dims.append(int(len(vals)))

    d_enc = sum(enc_dims)
    offsets = np.cumsum([0] + enc_dims)  # length d+1

    # Encode all training data
    n = X_bytes.shape[0]
    Z = np.empty((n, d_enc), np.float32)
    for j in range(d):
        p = enc_params[j]
        off, dim = offsets[j], enc_dims[j]
        if p["type"] == 0:
            Z[:, off] = (X_bytes[:, j].astype(np.float32) - p["mu"]) / p["sd"]
        else:
            idx = p["map"][X_bytes[:, j]]
            # one-hot
            Z[np.arange(n), off + idx] = 1.0

    # Train k-means per class
    all_cents = []
    for c in range(C):
        Zc = Z[y == c]
        cents = kmeans(Zc, K, rng)
        all_cents.append(cents)
    cents_all = np.vstack(all_cents)  # (K*C, d_enc)

    # Pack weights.bin
    # Header: magic, d, d_enc, K, C
    out = bytearray()
    out += struct.pack("<5I", 0x4E434331, d, d_enc, K, C)  # 'NCC1'
    # Per-feature params
    for j in range(d):
        p = enc_params[j]
        out += struct.pack("<B", p["type"])
        if p["type"] == 0:
            out += struct.pack("<ff", p["mu"], p["sd"])
        else:
            out += struct.pack("<B", p["V"])
            out += p["map"].tobytes()
    # Centroids flat (K*C * d_enc) float32 little-endian
    out += cents_all.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-ncc inference: ./infer weights.bin in.rec N
 * Input record: d bytes (original features). Output: 1 byte class index.
 * Weights format: magic(0x4E434331), d, d_enc, K, C; per-feature params; centroids[K*C][d_enc] float32.
 * Deterministic, single-threaded, libc+libm only. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    /* Parse header */
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wbuf;
    if (hdr[0] != 0x4E434331) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], d_enc = hdr[2], K = hdr[3], C = hdr[4];
    if (d <= 0 || d_enc <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }

    unsigned char *p = wbuf + 20;
    long remaining = nw - 20;

    /* Per-feature parameters */
    int *feat_type = malloc(d * sizeof(int));
    float *ord_mu = malloc(d * sizeof(float));
    float *ord_sd = malloc(d * sizeof(float));
    int *cat_V = malloc(d * sizeof(int));
    unsigned char **cat_map = malloc(d * sizeof(unsigned char*));
    int *enc_off = malloc((d+1) * sizeof(int));
    enc_off[0] = 0;

    for (int j = 0; j < d; j++) {
        if (remaining < 1) { fprintf(stderr, "truncated feature type\n"); return 3; }
        feat_type[j] = *p++;
        remaining--;
        if (feat_type[j] == 0) { /* ordinal */
            if (remaining < 8) { fprintf(stderr, "truncated ordinal params\n"); return 3; }
            ord_mu[j] = *(float*)p; p += 4;
            ord_sd[j] = *(float*)p; p += 4;
            remaining -= 8;
            enc_off[j+1] = enc_off[j] + 1;
        } else { /* categorical */
            if (remaining < 1) { fprintf(stderr, "truncated cat V\n"); return 3; }
            cat_V[j] = *p++;
            remaining--;
            int V = cat_V[j];
            if (remaining < 256) { fprintf(stderr, "truncated cat map\n"); return 3; }
            cat_map[j] = p;
            p += 256;
            remaining -= 256;
            enc_off[j+1] = enc_off[j] + V;
        }
    }
    if (enc_off[d] != d_enc) { fprintf(stderr, "encoded dimension mismatch\n"); return 3; }

    /* Centroids: (K*C) * d_enc floats */
    long cents_bytes = (long)K * C * d_enc * 4;
    if (remaining != cents_bytes) { fprintf(stderr, "centroids size mismatch: got %ld expected %ld\n", remaining, cents_bytes); return 3; }
    float *cents = (float*)p;

    /* Precompute sum of squares for each centroid and each categorical feature */
    float *cat_sum_sq = malloc((long)K * C * d * sizeof(float)); // only used for cat features, but simpler indexing
    for (int ci = 0; ci < K*C; ci++) {
        for (int j = 0; j < d; j++) {
            if (feat_type[j] == 1) {
                int off = enc_off[j];
                int V = cat_V[j];
                float ss = 0.0f;
                for (int v = 0; v < V; v++) {
                    float val = cents[(long)ci * d_enc + off + v];
                    ss += val * val;
                }
                cat_sum_sq[(long)ci * d + j] = ss;
            }
        }
    }

    float *dist = malloc((long)K * C * sizeof(float));
    float *enc_buf = malloc(d_enc * sizeof(float)); // reused per record

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld has %u bytes, expected %d\n", i, k, d); return 3; }

        /* Encode input into enc_buf */
        for (int j = 0; j < d; j++) {
            int off = enc_off[j];
            if (feat_type[j] == 0) {
                enc_buf[off] = (xi[j] - ord_mu[j]) / ord_sd[j];
            } else {
                int V = cat_V[j];
                unsigned char idx = cat_map[j][xi[j]];
                if (idx == 255) {
                    for (int v = 0; v < V; v++) enc_buf[off + v] = 0.0f;
                } else {
                    for (int v = 0; v < V; v++) enc_buf[off + v] = 0.0f;
                    enc_buf[off + idx] = 1.0f;
                }
            }
        }

        /* Compute squared distances to all centroids */
        for (int ci = 0; ci < K*C; ci++) {
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) {
                int off = enc_off[j];
                if (feat_type[j] == 0) {
                    float diff = enc_buf[off] - cents[(long)ci * d_enc + off];
                    d2 += diff * diff;
                } else {
                    unsigned char idx = cat_map[j][xi[j]];
                    if (idx == 255) {
                        d2 += cat_sum_sq[(long)ci * d + j];
                    } else {
                        float cval = cents[(long)ci * d_enc + off + idx];
                        d2 += 1.0f - 2.0f * cval + cat_sum_sq[(long)ci * d + j];
                    }
                }
            }
            dist[ci] = d2;
        }

        /* Find nearest centroid */
        int best_ci = 0;
        for (int ci = 1; ci < K*C; ci++) {
            if (dist[ci] < dist[best_ci]) best_ci = ci;
        }
        unsigned char pred = (unsigned char)(best_ci / K); // class index
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```