```hypothesis
Family: label-fm (factorization machine with rank-4 embeddings). It captures pairwise feature interactions crucial for tabular data (e.g., education×occupation) while staying far cheaper than GBT. The model adds a tiny interaction term (4 dims) on top of a linear baseline; inference is ~14×256×5 float lookups and a few vector ops per item. If dev accuracy ≤ label-linear (0.8524) or Ir/item exceeds ~2000 without accuracy gain, the approach fails.
```

```python
"""Factorization Machine (rank-4) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic, d=14, k=4, C=2, w0, L[14*256], E[14*256*4] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 15
MAGIC = 0x464D3134  # 'FM14' little-endian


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
    n, d = X.shape
    assert d == 14

    # --- encoding -------------------------------------------------
    offsets = []
    finfo = []
    d_total = 0
    for j, typ in enumerate(card["input"]["types"]):
        col = X[:, j]
        if typ == "ordinal":
            v = col.astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            offsets.append(d_total)
            finfo.append(("ordinal", mu, sd))
            d_total += 1
        else:
            cats = np.unique(col)
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            unseen = len(cats)
            cat_to_idx[255] = unseen
            offsets.append(d_total)
            finfo.append(("categorical", cat_to_idx, unseen + 1))
            d_total += unseen + 1

    # --- build dense design matrix --------------------------------
    Z = np.zeros((n, d_total), np.float32)
    for j, (typ, *rest) in enumerate(finfo):
        off = offsets[j]
        if typ == "ordinal":
            mu, sd = rest
            Z[:, off] = (X[:, j].astype(np.float32) - mu) / sd
        else:
            cat_to_idx, nc = rest
            for i in range(n):
                idx = cat_to_idx.get(X[i, j], unseen)
                Z[i, off + idx] = 1.0

    # --- parameters ------------------------------------------------
    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    w = np.zeros(d_total, np.float32)
    V = rng.normal(0, 0.01, (d_total, K)).astype(np.float32)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # --- training loop --------------------------------------------
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Zb, yb = Z[idx], y[idx]
            bsz = len(yb)

            # forward
            linear = w0 + Zb @ w
            S = Zb @ V                     # (bsz, K)
            S2 = (Zb ** 2) @ (V ** 2)      # (bsz, K)
            inter = 0.5 * np.sum(S * S - S2, axis=1)
            logit = linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32)   # (bsz,)

            # gradients
            gw0 = grad_logit.mean()
            gw = (Zb.T @ grad_logit) / bsz + L2 * w
            # d(inter)/dV = Zb.T @ (S - V * Zb.sum(0)[:,None])
            Zsum = Zb.sum(axis=0)          # (d_total,)
            gV = (Zb.T @ S) / bsz - V * (Zsum[:, None] / bsz) + L2 * V

            # Adam update
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # --- build lookup tables --------------------------------------
    L = np.zeros((d, 256), np.float32)
    E = np.zeros((d, 256, K), np.float32)
    for j, (typ, *rest) in enumerate(finfo):
        off = offsets[j]
        if typ == "ordinal":
            mu, sd = rest
            for v in range(256):
                x = (v - mu) / sd
                L[j, v] = w[off] * x
                E[j, v] = V[off] * x
        else:
            cat_to_idx, nc = rest
            for v in range(256):
                idx = cat_to_idx.get(v, cat_to_idx[255])
                gi = off + idx
                L[j, v] = w[gi]
                E[j, v] = V[gi]

    # --- write weights.bin ----------------------------------------
    out = struct.pack("<4i", MAGIC, d, K, 2)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (rank-4) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output: 1 byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3134) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *L = p; p += (size_t)d * 256;
    const float *E = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        float sum_V[4] = {0}, sum_V2[4] = {0};

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            size_t idx = (size_t)j * 256 + v;
            linear += L[idx];
            const float *e = E + idx * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_V[u] += val;
                sum_V2[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++)
            inter += 0.5f * (sum_V[u] * sum_V[u] - sum_V2[u]);
        float logit = linear + inter;
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```