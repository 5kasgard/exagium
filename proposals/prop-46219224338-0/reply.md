```hypothesis
Family: label-fm (Factorization Machine). FMs model all pairwise feature interactions via low-rank latent vectors, which is highly effective for tabular data with mixed categorical/numerical features like Adult. The 14-column structure (6 ordinal, 8 categorical) benefits from explicit interaction modeling that linear models miss. With latent dim k=8, inference cost is O(d*k) ~ 112 ops/item, far below label-gbdt. If dev accuracy does not exceed label-linear by >0.5%, the interactions capture no useful signal here.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes ordinal as z-scored continuous, categorical as
one-hot + unseen bucket. Trains FM with Adam on cross-entropy. Exports compact weights for O(d*k) inference."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8            # latent dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20
SAMPLES = 600000
MAX_EPOCHS = 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build encoding: for each original feature, compute expanded feature mapping
    # ordinal -> 1 continuous feature (z-scored)
    # categorical -> num_categories + 1 (unseen) one-hot features
    feature_type = []      # 0=ordinal, 1=categorical
    feature_offset = []    # start index in expanded feature vector
    feature_size = []      # number of expanded features
    ordinal_params = []    # (mu, sd) for ordinal
    cat_mappings = []      # for categorical: 256-byte array mapping byte->local_idx, num_cat

    D = 0
    for j, t in enumerate(types):
        feature_type.append(0 if t == "ordinal" else 1)
        feature_offset.append(D)
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            ordinal_params.append((float(mu), float(sd)))
            feature_size.append(1)
            D += 1
            cat_mappings.append(None)
        else:
            vals = np.unique(X[:, j])
            num_cat = len(vals)
            mapping = np.full(256, num_cat, dtype=np.uint8)  # unseen -> last index
            mapping[vals] = np.arange(num_cat, dtype=np.uint8)
            cat_mappings.append((mapping, num_cat + 1))
            feature_size.append(num_cat + 1)
            D += num_cat + 1
            ordinal_params.append(None)

    # Build expanded design matrix Z (n x D)
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        off = feature_offset[j]
        sz = feature_size[j]
        if feature_type[j] == 0:  # ordinal
            mu, sd = ordinal_params[j]
            Z[:, off] = (X[:, j].astype(np.float32) - mu) / sd
        else:  # categorical
            mapping, num_cat = cat_mappings[j]
            local_idx = mapping[X[:, j]]
            rows = np.arange(n)
            Z[rows, off + local_idx] = 1.0

    # Initialize parameters
    bias = np.zeros(C, dtype=np.float32)
    w_lin = rng.normal(0, 0.01, (D, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (D, K)).astype(np.float32)
    U = rng.normal(0, 0.01, (K, C)).astype(np.float32)

    params = [bias, w_lin, V, U]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]           # (B, D)
            yy = y[idx]          # (B,)
            B = len(yy)

            # Forward
            lin = z @ w_lin + bias                    # (B, C)
            h = z @ V                                 # (B, K)
            h2 = (z * z) @ (V * V)                    # (B, K)
            inter = 0.5 * (h * h - h2) @ U            # (B, C)
            logits = lin + inter

            # Softmax loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                       # (B, C)

            # Gradients
            dbias = dlogits.sum(axis=0)                           # (C,)
            dw_lin = z.T @ dlogits + L2 * w_lin                   # (D, C)

            # dU = inter_grad^T @ U? Wait: inter = 0.5*(h^2 - h2) @ U
            # dL/dU = (0.5*(h^2 - h2)).T @ dlogits
            inter_grad = 0.5 * (h * h - h2)                       # (B, K)
            dU = inter_grad.T @ dlogits + L2 * U                  # (K, C)

            # dV: dL/dV = z^T @ (dlogits @ U.T * (h - V * z?))
            # dL/dh = dlogits @ U.T                                 # (B, K)
            # dL/d(h^2) = 0.5 * dL/dh
            # dL/dh = dL/d(h^2) * 2h = dlogits @ U.T * h
            # dL/dh2 = -0.5 * dlogits @ U.T
            # dL/dV = z^T @ (dL/dh) - (z^2)^T @ (dL/dh2 * V) ... careful
            # Actually: h = zV, h2 = (z^2)(V^2)
            # dL/dV = z^T @ (dlogits @ U.T * h) - (z^2)^T @ (dlogits @ U.T * V) + L2*V
            dlogitsU = dlogits @ U.T                              # (B, K)
            dV = z.T @ (dlogitsU * h) - (z * z).T @ (dlogitsU * V) + L2 * V

            grads = [dbias, dw_lin, dV, dU]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, D, K, C, feature_type[14], feature_offset[14], feature_size[14]
    out = bytearray()
    out += struct.pack("<5i", 0x464D3130, d, D, K, C)
    out += bytes(feature_type)
    out += struct.pack("<" + "i" * d, *feature_offset)
    out += struct.pack("<" + "i" * d, *feature_size)

    # Per-feature params
    for j in range(d):
        if feature_type[j] == 0:
            mu, sd = ordinal_params[j]
            out += struct.pack("<2f", mu, sd)
        else:
            mapping, num_cat = cat_mappings[j]
            out += struct.pack("<i", num_cat)
            out += mapping.tobytes()

    # Parameters
    out += bias.astype("<f4").tobytes()
    out += w_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: 14-byte records. Output: 1-byte class index per record.
 * Weights format: magic(0x464D3130), d, D, K, C, types[d], offsets[d], sizes[d],
 *   per-feature params, bias[C], w_lin[D][C], V[D][K], U[K][C] (all float32 LE). */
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
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const uint32_t *hdr = (const uint32_t *)wb;
    if (nw < 20 || hdr[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], D = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 14 || C != 2 || K <= 0 || D <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    const unsigned char *p = wb + 20;
    uint8_t ftype[14];
    memcpy(ftype, p, 14); p += 14;
    int32_t foff[14], fsize[14];
    memcpy(foff, p, 14 * 4); p += 14 * 4;
    memcpy(fsize, p, 14 * 4); p += 14 * 4;

    float *ord_mu = malloc(d * sizeof(float));
    float *ord_sd = malloc(d * sizeof(float));
    unsigned char **cat_map = malloc(d * sizeof(unsigned char *));
    int *cat_num = malloc(d * sizeof(int));

    for (int j = 0; j < d; j++) {
        if (ftype[j] == 0) {
            ord_mu[j] = *(const float *)p; p += 4;
            ord_sd[j] = *(const float *)p; p += 4;
            cat_map[j] = NULL; cat_num[j] = 0;
        } else {
            cat_num[j] = *(const int32_t *)p; p += 4;
            cat_map[j] = (unsigned char *)p; p += 256;
            ord_mu[j] = ord_sd[j] = 0;
        }
    }

    const float *bias = (const float *)p; p += C * 4;
    const float *w_lin = (const float *)p; p += D * C * 4;
    const float *V = (const float *)p; p += D * K * 4;
    const float *U = (const float *)p; p += K * C * 4;

    long expected = p - wb;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *acc = malloc(C * sizeof(float));
    float *sum_vf = malloc(K * sizeof(float));
    float *sum_vf2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int f = 0; f < K; f++) { sum_vf[f] = 0.0f; sum_vf2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int off = foff[j];
            if (ftype[j] == 0) { // ordinal
                float val = (xi[j] - ord_mu[j]) / ord_sd[j];
                int idx = off;
                for (int c = 0; c < C; c++) acc[c] += w_lin[idx * C + c] * val;
                for (int f = 0; f < K; f++) {
                    float v = V[idx * K + f];
                    sum_vf[f] += v * val;
                    sum_vf2[f] += v * v * val * val;
                }
            } else { // categorical
                int local = cat_map[j][xi[j]];
                int idx = off + local;
                for (int c = 0; c < C; c++) acc[c] += w_lin[idx * C + c];
                for (int f = 0; f < K; f++) {
                    float v = V[idx * K + f];
                    sum_vf[f] += v;
                    sum_vf2[f] += v * v;
                }
            }
        }

        for (int f = 0; f < K; f++) {
            float inter = 0.5f * (sum_vf[f] * sum_vf[f] - sum_vf2[f]);
            for (int c = 0; c < C; c++) acc[c] += inter * U[f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```