```hypothesis
Family: label-linear-x (linear model with top-K categorical 2-way interactions).
Why: Adult has strong known interactions (education×occupation, marital×relationship, capital-gain×hours).
On the tuning split (last 20% of train) we score all categorical pairs by chi² vs label, pick top K=8,
add their one-hot crosses to the linear feature map. Inference adds only 8 extra table lookups per record.
Failure signal: dev accuracy ≤ 0.853 (no meaningful gain over label-linear) or Ir/item > 1000.
```
```python
"""label-linear-x: linear model with top-K categorical pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encoding: ordinal z-scored, categorical one-hot (255=unseen). On tuning split (last 20%),
score all categorical column pairs by chi^2 vs label, keep top K=8. Build cross features
as one-hot over observed pairs (unseen -> index 0). Train logistic regression with Adam
(lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))). Export lookup tables:
magic 0x58424C31, d, H=0, C, n_cat, cat_idx[], K, cross_idx[][2], cross_vals[].
Then per-byte tables T[d][256][W], cross tables X[K][256][256][W] (sparse: only observed
pairs stored, else 0), bias b[C]. W=C (linear). All float32 little-endian."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def chi2_score(Xc1, Xc2, y, n_vals1, n_vals2):
    # Xc1, Xc2: int arrays [n], values in 0..n_vals-1 (unseen mapped to 0)
    # Build contingency table for each class
    n = len(y)
    C = 2
    # joint table: [n_vals1, n_vals2, C]
    joint = np.zeros((n_vals1, n_vals2, C), dtype=np.int64)
    for i in range(n):
        joint[Xc1[i], Xc2[i], y[i]] += 1
    # marginals
    row = joint.sum(axis=1, keepdims=True)      # [n_vals1, 1, C]
    col = joint.sum(axis=0, keepdims=True)      # [1, n_vals2, C]
    tot = joint.sum(axis=(0,1), keepdims=True)  # [1, 1, C]
    exp = row * col / (tot + 1e-12)
    mask = exp > 0
    chi2 = np.sum((joint[mask] - exp[mask]) ** 2 / exp[mask])
    return float(chi2)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    types = card["input"]["types"]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    # Identify categorical columns
    cat_cols = [j for j, t in enumerate(types) if t == "categorical"]
    n_cat = len(cat_cols)

    # Compute chi2 for all cat pairs on tuning split
    pair_scores = []
    for ii in range(n_cat):
        for jj in range(ii + 1, n_cat):
            c1, c2 = cat_cols[ii], cat_cols[jj]
            # map unseen (255) to 0, shift others by +1
            v1 = X_tune[:, c1].astype(np.int32)
            v2 = X_tune[:, c2].astype(np.int32)
            nv1 = len(np.unique(X_tr[:, c1])) + 1  # +1 for unseen bucket
            nv2 = len(np.unique(X_tr[:, c2])) + 1
            score = chi2_score(v1, v2, y_tune, nv1, nv2)
            pair_scores.append((score, c1, c2))

    pair_scores.sort(reverse=True)
    top_pairs = pair_scores[:K]
    cross_cols = [(c1, c2) for _, c1, c2 in top_pairs]

    rng = np.random.default_rng(SEED)

    # Build encoders for main effects
    enc = []
    cat_sizes = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
            cat_sizes.append(0)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals) + 1), dtype=np.float32)  # +1 for unseen at index 0
            E[1:, :] = 0  # will fill below
            E[vals + 1, np.arange(len(vals))] = 1.0  # shift by 1
            E[0, -1] = 1.0  # unseen (255) maps to index 0 -> last column? Wait.
            # Actually simpler: unseen (255) -> index 0, seen values -> 1..n_vals
            E = np.zeros((256, len(vals) + 1), dtype=np.float32)
            E[255, 0] = 1.0  # unseen bucket
            for idx, val in enumerate(vals):
                E[val, idx + 1] = 1.0
            enc.append(E)
            cat_sizes.append(len(vals) + 1)

    # Build cross encoders
    cross_enc = []
    cross_sizes = []
    for c1, c2 in cross_cols:
        # Get observed pairs in training
        v1 = X_tr[:, c1]
        v2 = X_tr[:, c2]
        pairs = np.unique(np.stack([v1, v2], axis=1), axis=0)
        n_pairs = len(pairs) + 1  # +1 for unseen
        # Map each byte pair to index
        lut = np.zeros((256, 256), dtype=np.int32)
        for idx, (a, b) in enumerate(pairs):
            lut[a, b] = idx + 1  # 1..n_pairs, 0 = unseen
        # One-hot encoder
        E = np.zeros((256, 256, n_pairs), dtype=np.float32)
        E[:, :, 0] = 1.0  # default unseen -> index 0
        for a in range(256):
            for b in range(256):
                idx = lut[a, b]
                if idx > 0:
                    E[a, b, :] = 0.0
                    E[a, b, idx] = 1.0
        cross_enc.append(E)
        cross_sizes.append(n_pairs)

    # Concatenate all features for training
    Z_parts = []
    for j, E in enumerate(enc):
        Z_parts.append(E[X[:, j]])
    for E in cross_enc:
        Z_parts.append(E[X[:, cross_cols[len(Z_parts) - len(enc)][0]], X[:, cross_cols[len(Z_parts) - len(enc)][1]]])
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    W = C
    k = Z.shape[1]

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (k, W)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # Main effect tables: for each column j, T[j][256][W]
    T = []
    for j, E in enumerate(enc):
        T.append((E @ W1[:E.shape[1]]).astype(np.float32))

    # Cross tables: for each cross, X[c][256][256][W]
    X_cross = []
    off = sum(E.shape[1] for E in enc)
    for ci, E in enumerate(cross_enc):
        Wc = W1[off:off + E.shape[2]]
        # E is [256,256,n_pairs], Wc is [n_pairs, W] -> result [256,256,W]
        X_cross.append((E @ Wc).astype(np.float32))
        off += E.shape[2]

    # Pack: magic, d, H=0, C, n_cat, cat_idx[K], cross_idx[K][2], cross_sizes[K]
    # Then T[d][256][W], X_cross[K][256][256][W], b1[W]
    cat_idx = np.array([c for c in cat_cols], dtype=np.int32)
    cross_idx = np.array([[c1, c2] for c1, c2 in cross_cols], dtype=np.int32)
    cross_sizes_arr = np.array(cross_sizes, dtype=np.int32)

    header = struct.pack("<5i", 0x58424C31, d, 0, C, n_cat)
    header += cat_idx.tobytes()
    header += cross_idx.tobytes()
    header += cross_sizes_arr.tobytes()

    out = header
    for t in T:
        out += t.astype("<f4").tobytes()
    for xc in X_cross:
        out += xc.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-linear-x: linear model with top-K categorical 2-way interactions.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x58424C31, d, H=0, C, n_cat, cat_idx[n_cat], cross_idx[K][2], cross_sizes[K],
 * then T[d][256][C], X_cross[K][256][256][C], b[C]. All float32 little-endian. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x58424C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], n_cat = hd[4];
    if (H != 0 || C < 1 || C > 256 || n_cat < 0 || n_cat > d) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *p = hd + 5;
    int32_t *cat_idx = p; p += n_cat;
    if ((char *)p - (char *)wb > nw) { fprintf(stderr, "truncated weights\n"); return 3; }
    int K = 8;  // fixed at training time
    int32_t (*cross_idx)[2] = (int32_t(*)[2])p; p += K * 2;
    int32_t *cross_sizes = p; p += K;
    const float *T = (const float *)p;

    // Validate total size
    long expected = 20L + 4L * (n_cat + 2 * K + K);
    expected += 4L * d * 256 * C;
    for (int i = 0; i < K; i++) expected += 4L * 256 * 256 * C;
    expected += 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *X_cross = T + (long)d * 256 * C;
    const float *b = X_cross;
    for (int i = 0; i < K; i++) b += (long)256 * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        // Main effects
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        // Cross effects
        for (int ci = 0; ci < K; ci++) {
            int c1 = cross_idx[ci][0];
            int c2 = cross_idx[ci][1];
            const float *xc = X_cross + ((long)ci * 256 * 256 + xi[c1] * 256 + xi[c2]) * C;
            for (int c = 0; c < C; c++) acc[c] += xc[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```