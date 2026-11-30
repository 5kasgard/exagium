```hypothesis
Factorization Machine (FM) on the 14 input fields with K=8 embeddings per field.
Ordinal fields are z-scored and share one embedding vector; categorical fields get an embedding per observed category.
The FM captures pairwise field interactions at O(d*K) cost, which should improve over linear (0.8524) while staying
much cheaper than GBT. If dev accuracy stays ≤0.8524 or instructions/item exceed label-linear by >2×, the idea fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x464D5442, d, K, C, w0, then for each field 256 linear weights and 256*K embeddings (float32)."""
import json, math, struct, sys
import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 30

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
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encodings: for each field, produce (is_ordinal, params)
    # ordinal: (mu, sd), categorical: (map[256] -> idx, n_cats)
    enc = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            v = col.astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc.append((True, (mu, sd)))
        else:
            vals, inv = np.unique(col, return_inverse=True)
            n_cats = len(vals) + 1  # +1 for unseen (255)
            mp = np.full(256, n_cats - 1, dtype=np.int32)
            mp[vals] = np.arange(len(vals))
            enc.append((False, (mp, n_cats)))

    # Parameters
    w0 = 0.0
    lin = []   # per field: array of 256 floats (will fill after training)
    emb = []   # per field: array of (256, K) floats
    # For training we keep raw params per field
    raw_lin = []  # ordinal: scalar w_j; categorical: array[n_cats]
    raw_emb = []  # ordinal: vector K; categorical: array[n_cats, K]
    for j, (is_ord, par) in enumerate(enc):
        if is_ord:
            raw_lin.append(0.0)
            raw_emb.append(rng.normal(0, 0.01, K).astype(np.float32))
        else:
            _, n_cats = par
            raw_lin.append(np.zeros(n_cats, np.float32))
            raw_emb.append(rng.normal(0, 0.01, (n_cats, K)).astype(np.float32))

    # Adam state
    def adam_init(params):
        return [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    all_params = [np.array([w0], np.float32)] + raw_lin + raw_emb
    state = adam_init(all_params)
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)
            # Forward
            # w0
            score = w0 * np.ones(m, np.float32)
            sum_e = np.zeros((m, K), np.float32)
            sum_e2 = np.zeros((m, K), np.float32)
            lin_vals = np.zeros((m, d), np.float32)
            emb_vals = np.zeros((m, d, K), np.float32)

            for j, (is_ord, par) in enumerate(enc):
                col = xb[:, j]
                if is_ord:
                    mu, sd = par
                    xv = (col.astype(np.float32) - mu) / sd
                    wj = raw_lin[j]
                    vj = raw_emb[j]
                    lin_vals[:, j] = wj * xv
                    emb_vals[:, j, :] = xv[:, None] * vj
                else:
                    mp, _ = par
                    cat_idx = mp[col]
                    wj = raw_lin[j]
                    vj = raw_emb[j]
                    lin_vals[:, j] = wj[cat_idx]
                    emb_vals[:, j, :] = vj[cat_idx]

            score += lin_vals.sum(axis=1)
            sum_e = emb_vals.sum(axis=1)
            sum_e2 = (emb_vals * emb_vals).sum(axis=1)
            inter = 0.5 * ((sum_e * sum_e).sum(axis=1) - sum_e2.sum(axis=1))
            score += inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yb).astype(np.float32)  # m

            # Gradients
            grad_w0 = g.mean()
            grad_lin = [np.zeros_like(p) for p in raw_lin]
            grad_emb = [np.zeros_like(p) for p in raw_emb]

            # sum_e_minus_ej = sum_e[:, None, :] - emb_vals  # m,d,K
            sum_e_exp = sum_e[:, None, :]  # m,1,K
            for j in range(d):
                # dL/dlin_j = g
                if enc[j][0]:  # ordinal
                    xv = (xb[:, j].astype(np.float32) - enc[j][1][0]) / enc[j][1][1]
                    grad_lin[j] = (g * xv).mean() + L2 * raw_lin[j]
                    # dL/demb_j = g * xv * (sum_e - emb_j)
                    diff = sum_e_exp - emb_vals[:, j, :]  # m,K
                    grad_emb[j] = (g[:, None] * xv[:, None] * diff).mean(axis=0) + L2 * raw_emb[j]
                else:
                    mp, _ = enc[j][1]
                    cat_idx = mp[xb[:, j]]
                    # accumulate per category
                    np.add.at(grad_lin[j], cat_idx, g)
                    grad_lin[j] /= m
                    grad_lin[j] += L2 * raw_lin[j]
                    diff = sum_e_exp - emb_vals[:, j, :]  # m,K
                    np.add.at(grad_emb[j], cat_idx, g[:, None] * diff)
                    grad_emb[j] /= m
                    grad_emb[j] += L2 * raw_emb[j]

            # Adam update
            grads = [np.array([grad_w0], np.float32)] + grad_lin + grad_emb
            t += 1
            for i, (p, gr) in enumerate(zip(all_params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            w0 = all_params[0][0]

    # Build lookup tables for inference: 256 linear + 256*K embeddings per field
    out_lin = []
    out_emb = []
    for j, (is_ord, par) in enumerate(enc):
        lin256 = np.zeros(256, np.float32)
        emb256 = np.zeros((256, K), np.float32)
        if is_ord:
            mu, sd = par
            wj = raw_lin[j]
            vj = raw_emb[j]
            for b in range(256):
                xv = (b - mu) / sd
                lin256[b] = wj * xv
                emb256[b] = xv * vj
        else:
            mp, _ = par
            wj = raw_lin[j]
            vj = raw_emb[j]
            for b in range(256):
                idx = mp[b]
                lin256[b] = wj[idx]
                emb256[b] = vj[idx]
        out_lin.append(lin256)
        out_emb.append(emb256)

    # Write weights.bin
    magic = 0x464D5442  # 'FMTB'
    hdr = struct.pack("<5I", magic, d, K, C, 0)  # last placeholder for w0
    with open(sys.argv[4], "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<f", w0))
        for j in range(d):
            f.write(out_lin[j].astype("<f4").tobytes())
            f.write(out_emb[j].astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D5442) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    float w0 = *(float *)(hd + 5);
    const float *lin = (const float *)(hd + 6);           // d * 256
    const float *emb = lin + (long)d * 256;               // d * 256 * K
    long expected = 20 + 4L + 4L * ((long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_e[8], sum_e2[8];
    unsigned char rec[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = w0;
        for (int u = 0; u < K; u++) { sum_e[u] = 0.0f; sum_e2[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            score += lin[(long)j * 256 + b];
            const float *e = emb + ((long)j * 256 + b) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_e[u] += val;
                sum_e2[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_e[u] * sum_e[u] - sum_e2[u];
        score += 0.5f * inter;
        rec[0] = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, rec, 1);
    }
    return 0;
}
```