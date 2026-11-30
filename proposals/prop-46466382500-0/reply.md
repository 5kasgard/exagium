```hypothesis
Factorization Machine (label-fm) on the 14 raw fields: 5 ordinal (z-scored) + 9 categorical (learned embeddings, 256 incl. unseen). Pairwise interactions via k=8 embeddings capture categorical×categorical and categorical×ordinal effects that linear models miss. Inference is O(14·k) using the (∑v)²−∑v² trick, so cost stays near label-linear. If dev accuracy ≤0.855, interactions don't help this task.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. 14 fields (5 ordinal z-scored, 9 categorical 256-valued).
Model: w0 + Σ w_i x_i + ½ Σ_k [(Σ_i v_ik x_i)² - Σ_i (v_ik x_i)²]. Binary logistic loss, Adam, L2."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 50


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
    types = card["input"]["types"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    no, nc = len(ord_idx), len(cat_idx)
    assert no == 5 and nc == 9

    rng = np.random.default_rng(SEED)

    # Ordinal normalization stats (on training data)
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    # Parameters
    w0 = np.float32(0.0)
    # Linear weights: ordinal (no) + categorical (nc*256)
    w_ord = np.zeros(no, np.float32)
    w_cat = np.zeros((nc, 256), np.float32)
    # Embeddings: ordinal (no, K) + categorical (nc, 256, K)
    v_ord = (rng.normal(0, 0.01, (no, K))).astype(np.float32)
    v_cat = (rng.normal(0, 0.01, (nc, 256, K))).astype(np.float32)

    params = [w_ord, w_cat, v_ord, v_cat]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        """Xb: (bs, 14) uint8. Returns logits (bs,)"""
        bs = Xb.shape[0]
        # Linear part
        lin = np.full(bs, w0, np.float32)
        # Ordinal
        x_ord = ((Xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std)
        lin += x_ord @ w_ord
        # Categorical
        for ci, j in enumerate(cat_idx):
            lin += w_cat[ci, Xb[:, j]]
        # Interaction part: 0.5 * sum_k [ (sum_i v_ik x_i)^2 - sum_i (v_ik x_i)^2 ]
        # Accumulate sum_v and sum_v2 per k
        sum_v = np.zeros((bs, K), np.float32)
        sum_v2 = np.zeros((bs, K), np.float32)
        # Ordinal contributions
        for oi in range(no):
            xv = x_ord[:, oi:oi+1] * v_ord[oi:oi+1, :]  # (bs, K)
            sum_v += xv
            sum_v2 += xv * xv
        # Categorical contributions
        for ci, j in enumerate(cat_idx):
            idx = Xb[:, j]
            xv = v_cat[ci, idx, :]  # (bs, K)
            sum_v += xv
            sum_v2 += xv * xv
        inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
        return lin + inter

    def sg(logits, yy):
        """Logistic gradient wrt logits"""
        p = 1.0 / (1.0 + np.exp(-logits))
        p[np.arange(len(yy)), yy] -= 1.0
        return (p / len(yy)).astype(np.float32)  # (bs,)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yy = X[idx], y[idx]
            bs = len(idx)

            # Forward
            logits = forward(Xb)
            g = sg(logits.reshape(-1, 1), yy)  # (bs,)

            # Gradients
            gw_ord = np.zeros(no, np.float32)
            gw_cat = np.zeros((nc, 256), np.float32)
            gv_ord = np.zeros((no, K), np.float32)
            gv_cat = np.zeros((nc, 256, K), np.float32)

            # Linear gradients
            gw_ord += (g[:, None] * x_ord[idx]).sum(axis=0)
            for ci, j in enumerate(cat_idx):
                np.add.at(gw_cat[ci], Xb[:, j], g)

            # Interaction gradients
            # Recompute sum_v for this batch
            sum_v = np.zeros((bs, K), np.float32)
            for oi in range(no):
                sum_v += x_ord[idx, oi:oi+1] * v_ord[oi:oi+1, :]
            for ci, j in enumerate(cat_idx):
                sum_v += v_cat[ci, Xb[:, j], :]

            # dL/d(v_ik) = g * (sum_v_k - v_ik x_i) * x_i
            # Ordinal
            for oi in range(no):
                xi = x_ord[idx, oi:oi+1]  # (bs, 1)
                vi = v_ord[oi:oi+1, :]    # (1, K)
                grad_v = g[:, None] * (sum_v - xi * vi) * xi  # (bs, K)
                gv_ord[oi] += grad_v.sum(axis=0)
            # Categorical
            for ci, j in enumerate(cat_idx):
                idx_cat = Xb[:, j]
                vi = v_cat[ci, idx_cat, :]  # (bs, K)
                grad_v = g[:, None] * (sum_v - vi)  # (bs, K)
                np.add.at(gv_cat[ci], idx_cat, grad_v)

            # L2 regularization
            gw_ord += L2 * w_ord
            gw_cat += L2 * w_cat
            gv_ord += L2 * v_ord
            gv_cat += L2 * v_cat

            grads = [gw_ord, gw_cat, gv_ord, gv_cat]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # Magic, d, K, no, nc, ord_idx[], cat_idx[]
    # ord_mean[no], ord_std[no]
    # w0, w_ord[no], w_cat[nc*256]
    # v_ord[no*K], v_cat[nc*256*K]
    out = struct.pack("<6i", 0x464D5442, d, K, no, nc, 0)  # magic=BTMF
    out += struct.pack(f"<{no}i", *ord_idx)
    out += struct.pack(f"<{nc}i", *cat_idx)
    out += ord_mean.astype("<f4").tobytes()
    out += ord_std.astype("<f4").tobytes()
    out += struct.pack("<f", w0)
    out += w_ord.astype("<f4").tobytes()
    out += w_cat.astype("<f4").tobytes()
    out += v_ord.astype("<f4").tobytes()
    out += v_cat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (5 ordinal, 9 categorical). Output: 1 byte class (0/1). */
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
    if (nw < 24 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], no = hd[3], nc = hd[4];
    if (d != 14 || no != 5 || nc != 9 || K != 8) { fprintf(stderr, "bad header dims\n"); return 3; }
    int expected = 24 + 4*(no+nc) + 4*(no+nc) + 4 + 4*no + 4*nc*256 + 4*no*K + 4*nc*256*K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %d\n", nw, expected); return 3; }

    int *ord_idx = (int *)(hd + 6);
    int *cat_idx = ord_idx + no;
    float *ord_mean = (float *)(cat_idx + nc);
    float *ord_std = ord_mean + no;
    float *w0 = ord_std + no;
    float *w_ord = w0 + 1;
    float *w_cat = w_ord + no;
    float *v_ord = w_cat + nc * 256;
    float *v_cat = v_ord + no * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[8], sum_v2[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }

        // Linear part
        float logit = *w0;
        // Ordinal
        for (int oi = 0; oi < no; oi++) {
            float xv = (xi[ord_idx[oi]] - ord_mean[oi]) / ord_std[oi];
            logit += xv * w_ord[oi];
        }
        // Categorical
        for (int ci = 0; ci < nc; ci++) {
            logit += w_cat[ci * 256 + xi[cat_idx[ci]]];
        }

        // Interaction part
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }
        // Ordinal
        for (int oi = 0; oi < no; oi++) {
            float xv = (xi[ord_idx[oi]] - ord_mean[oi]) / ord_std[oi];
            const float *vi = v_ord + oi * K;
            for (int kk = 0; kk < K; kk++) {
                float t = xv * vi[kk];
                sum_v[kk] += t;
                sum_v2[kk] += t * t;
            }
        }
        // Categorical
        for (int ci = 0; ci < nc; ci++) {
            const float *vi = v_cat + (ci * 256 + xi[cat_idx[ci]]) * K;
            for (int kk = 0; kk < K; kk++) {
                float t = vi[kk];
                sum_v[kk] += t;
                sum_v2[kk] += t * t;
            }
        }
        for (int kk = 0; kk < K; kk++) {
            logit += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```