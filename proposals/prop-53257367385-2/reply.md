```hypothesis
Family: ga2m (Generalized Additive Model with top-K pairwise interactions). Adult has 6 ordinal (quantized) and 8 categorical features; main effects capture univariate trends, while a small budget of 2D interactions (categorical×categorical and categorical×ordinal) captures key synergies (e.g., education×occupation, marital-status×sex) that linear models miss. Training uses cyclic coordinate descent on logistic loss with L2 regularization, selecting interactions by gradient-based H-statistic. Inference is a sum of 1D and 2D lookup tables: ~24 table lookups/item, targeting <500 Ir/item. If dev accuracy ≤ 0.8664 or Ir/item > 1000, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-3
MAX_ROUNDS = 200
TOP_K_INTERACTIONS = 12
MIN_CHANGE = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert C == 2
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Compute cardinalities (unique values per feature + 1 for unseen=255)
    cards = []
    for j in range(d):
        uniq = np.unique(X[:, j])
        cards.append(len(uniq) + 1)  # +1 for unseen bucket 255
    cards = np.array(cards, dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(cards)[:-1]])
    total_main = int(cards.sum())

    # Main effects: flat array of size total_main
    main = np.zeros(total_main, dtype=np.float32)

    # Candidate interactions: all categorical x categorical, categorical x ordinal
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cand_pairs = []
    for i in cat_idx:
        for j in cat_idx:
            if i < j:
                cand_pairs.append((i, j))
        for j in ord_idx:
            cand_pairs.append((i, j))
    # Also ordinal x ordinal? Skip for budget - main effects capture most
    n_cand = len(cand_pairs)

    # Coordinate descent on main effects
    print(f"Training main effects: n={n}, d={d}, total_main={total_main}", file=sys.stderr)
    for rd in range(MAX_ROUNDS):
        max_delta = 0.0
        order = rng.permutation(d)
        for j in order:
            off = offsets[j]
            c = cards[j]
            # Compute current predictions without feature j
            pred = np.zeros(n, dtype=np.float32)
            for k in range(d):
                if k == j: continue
                idx = X[:, k] + offsets[k]
                pred += main[idx]
            # Add interactions later? For main effect fitting, ignore interactions first pass
            # Logistic gradient
            p = sigmoid(pred)
            grad = (p - y).astype(np.float32)  # n
            hess = p * (1 - p)  # n
            # Bin gradients by feature value
            g_bin = np.zeros(c, dtype=np.float32)
            h_bin = np.zeros(c, dtype=np.float32)
            np.add.at(g_bin, X[:, j], grad)
            np.add.at(h_bin, X[:, j], hess)
            # Update with L2
            for v in range(c):
                if h_bin[v] > 0:
                    delta = -g_bin[v] / (h_bin[v] + L2)
                    main[off + v] += LR * delta
                    max_delta = max(max_delta, abs(delta))
        if max_delta < MIN_CHANGE:
            print(f"Main effects converged at round {rd}, max_delta={max_delta}", file=sys.stderr)
            break

    # Compute interaction strengths (H-statistic approximation)
    print(f"Scoring {n_cand} candidate interactions...", file=sys.stderr)
    pred_main = np.zeros(n, dtype=np.float32)
    for j in range(d):
        pred_main += main[X[:, j] + offsets[j]]
    
    # Residuals for interaction fitting
    p = sigmoid(pred_main)
    grad = (p - y).astype(np.float32)  # n
    
    # For each candidate pair, compute variance of cross-partial (simplified)
    scores = []
    for (i, j) in cand_pairs:
        ci, cj = cards[i], cards[j]
        # Bin mean gradient
        g_ij = np.zeros((ci, cj), dtype=np.float32)
        cnt = np.zeros((ci, cj), dtype=np.int32)
        np.add.at(g_ij, (X[:, i], X[:, j]), grad)
        np.add.at(cnt, (X[:, i], X[:, j]), 1)
        g_ij = np.where(cnt > 0, g_ij / cnt, 0.0)
        # H-statistic: variance of g_ij minus main effect contributions
        gi = g_ij.mean(axis=1, keepdims=True)
        gj = g_ij.mean(axis=0, keepdims=True)
        g0 = g_ij.mean()
        h2 = np.mean((g_ij - gi - gj + g0) ** 2)
        scores.append((h2, i, j, ci, cj))
    
    scores.sort(reverse=True)
    selected = scores[:TOP_K_INTERACTIONS]
    print(f"Selected {len(selected)} interactions:", [(f"{i}x{j}:{s:.6f}") for s,i,j,ci,cj in selected], file=sys.stderr)

    # Interaction tables: flat storage
    inter_data = []
    inter_info = []  # (i, j, off_i, stride_i, off_j, stride_j, data_offset, ci, cj)
    data_offset = 0
    for s, i, j, ci, cj in selected:
        stride_i = cj
        stride_j = 1
        inter_info.append((i, j, offsets[i], offsets[j], data_offset, ci, cj))
        inter_data.append(np.zeros(ci * cj, dtype=np.float32))
        data_offset += ci * cj
    inter_flat = np.concatenate(inter_data) if inter_data else np.zeros(0, dtype=np.float32)

    # Fit interactions with coordinate descent (main effects fixed)
    print(f"Training {len(selected)} interactions...", file=sys.stderr)
    for rd in range(MAX_ROUNDS):
        max_delta = 0.0
        for idx, (i, j, off_i, off_j, data_off, ci, cj) in enumerate(inter_info):
            # Current prediction without this interaction
            pred = pred_main.copy()
            for k, (i2, j2, off_i2, off_j2, data_off2, ci2, cj2) in enumerate(inter_info):
                if k == idx: continue
                ii = X[:, i2] + off_i2
                jj = X[:, j2] + off_j2
                pred += inter_flat[data_off2 + ii * cj2 + jj]
            p = sigmoid(pred)
            grad = (p - y).astype(np.float32)
            hess = p * (1 - p)
            # Bin by (i,j)
            g_bin = np.zeros((ci, cj), dtype=np.float32)
            h_bin = np.zeros((ci, cj), dtype=np.float32)
            np.add.at(g_bin, (X[:, i], X[:, j]), grad)
            np.add.at(h_bin, (X[:, i], X[:, j]), hess)
            # Update
            flat_idx = data_off + np.arange(ci * cj)
            g_flat = g_bin.ravel()
            h_flat = h_bin.ravel()
            mask = h_flat > 0
            delta = np.zeros_like(g_flat)
            delta[mask] = -g_flat[mask] / (h_flat[mask] + L2)
            inter_flat[flat_idx] += LR * delta
            max_delta = max(max_delta, np.max(np.abs(delta[mask])) if np.any(mask) else 0.0)
        if max_delta < MIN_CHANGE:
            print(f"Interactions converged at round {rd}, max_delta={max_delta}", file=sys.stderr)
            break

    # Recompute final predictions for bias calibration? No bias term - intercept absorbed in main effects
    # Pack weights
    # Format: magic, d, total_main, n_inter, cards[d], offsets[d], main[total_main], 
    #   for each inter: i, j, ci, cj, data_off, stride_i, stride_j, then inter_flat
    magic = 0x4741324D  # 'GA2M'
    n_inter = len(selected)
    out = struct.pack("<4i", magic, d, total_main, n_inter)
    out += cards.astype("<i4").tobytes()
    out += offsets.astype("<i4").tobytes()
    out += main.astype("<f4").tobytes()
    for (i, j, off_i, off_j, data_off, ci, cj) in inter_info:
        out += struct.pack("<7i", i, j, ci, cj, data_off, cj, 1)  # stride_i=cj, stride_j=1
    out += inter_flat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Written weights: {len(out)} bytes", file=sys.stderr)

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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 16 || hdr[0] != 0x4741324D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1];
    int total_main = hdr[2];
    int n_inter = hdr[3];
    if (d != 14) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }

    int32_t *p = hdr + 4;
    int32_t *cards = p; p += d;
    int32_t *offsets = p; p += d;
    float *main = (float *)p; p += total_main;

    struct Inter {
        int i, j, ci, cj, data_off, stride_i, stride_j;
    } *inters = malloc(n_inter * sizeof(struct Inter));
    for (int k = 0; k < n_inter; k++) {
        inters[k].i = p[0];
        inters[k].j = p[1];
        inters[k].ci = p[2];
        inters[k].cj = p[3];
        inters[k].data_off = p[4];
        inters[k].stride_i = p[5];
        inters[k].stride_j = p[6];
        p += 7;
    }
    float *inter_flat = (float *)p;

    // Expected size check
    long expected = 16L + 4L * (2L * d + total_main + 7L * n_inter) + 4L * (long)(inter_flat - (float *)wb);
    // Not strict check, just validate we can read

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long idx = 0; idx < N; idx++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", idx, k, d); return 3; }

        float score = 0.0f;
        // Main effects
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= cards[j]) v = cards[j] - 1; // unseen -> last bucket (should be 255 mapped to cards[j]-1)
            score += main[offsets[j] + v];
        }
        // Interactions
        for (int k = 0; k < n_inter; k++) {
            struct Inter *it = &inters[k];
            int vi = xi[it->i];
            int vj = xi[it->j];
            if (vi >= it->ci) vi = it->ci - 1;
            if (vj >= it->cj) vj = it->cj - 1;
            score += inter_flat[it->data_off + vi * it->stride_i + vj * it->stride_j];
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0; // sigmoid(score) > 0.5 <=> score > 0
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```