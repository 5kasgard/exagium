```hypothesis
Family: label-spatial (linear + adjacent-pixel pairwise interactions).
Why: Digits are defined by local stroke topology; label-linear treats 64 pixels independently. Adding 112 horizontal/vertical neighbor products (8×7×2) captures edge/corner structure with only ~1120 extra weights (10 classes). Training uses the same deterministic Adam loop; inference adds one tight loop over the fixed edge list.
Failure signal: dev accuracy ≤ 0.962 (no meaningful gain over label-linear's 0.9613).
```
```python
"""label-spatial: linear model with adjacent-pixel pairwise interactions for 8x8 grid.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports lookup tables + edge weights.
Magic 0x5350544C ('SPTL'), d, H=0, C, edge_count; then T[d][256][C], b1[C], E[edge_count][C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]  # 64
    rng = np.random.default_rng(SEED)

    # Build edge list for 8x8 grid: horizontal (r, c) -> (r, c+1), vertical (r, c) -> (r+1, c)
    edges = []
    for r in range(8):
        for c in range(7):
            edges.append((r * 8 + c, r * 8 + c + 1))
    for r in range(7):
        for c in range(8):
            edges.append((r * 8 + c, (r + 1) * 8 + c))
    E = len(edges)  # 112

    # Per-pixel ordinal encoding (z-scored per pixel)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256, 1)
    Z1 = np.concatenate([enc[j][X[:, j]] for j in range(d)], axis=1).astype(np.float32)  # (n, d)

    # Pairwise interaction features for edges
    Z2 = np.empty((X.shape[0], E), dtype=np.float32)
    for e, (i, j) in enumerate(edges):
        Z2[:, e] = Z1[:, i] * Z1[:, j]

    Z = np.concatenate([Z1, Z2], axis=1)  # (n, d + E)
    k = Z.shape[1]  # 64 + 112 = 176
    n = Z.shape[0]

    # Linear weights: W1 (k, C), b1 (C,)
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W1 + b1, yy)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: per-pixel lookup tables T[d][256][C], bias b1[C], edge weights E[E][C]
    T = np.empty((d, 256, C), dtype=np.float32)
    for j in range(d):
        T[j] = enc[j] @ W1[j:j+1, :]  # (256,1) @ (1,C) -> (256,C)

    # Edge weights: rows of W1 corresponding to interaction features
    W_edge = W1[d:d+E, :]  # (E, C)

    magic = 0x5350544C  # 'SPTL'
    out = struct.pack("<5i", magic, d, 0, C, E)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W_edge.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spatial infer: linear + adjacent-pixel pairwise interactions.
 * ./infer weights.bin in.rec N
 * Weights layout (little-endian):
 *   int32 magic=0x5350544C, d, H=0, C, E
 *   float T[d][256][C], b1[C], W_edge[E][C]
 * Edges are fixed 8x8 grid order: 56 horizontal then 56 vertical. */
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

/* Fixed edge list for 8x8: 56 horizontal, 56 vertical */
static const uint16_t edges[112][2] = {
    /* horizontal (row, col) -> (row, col+1) */
    {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},
    {8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},
    {16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},
    {24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},
    {32,33},{33,34},{34,35},{35,36},{36,37},{37,38},{38,39},
    {40,41},{41,42},{42,43},{43,44},{44,45},{45,46},{46,47},
    {48,49},{49,50},{50,51},{51,52},{52,53},{53,54},{54,55},
    {56,57},{57,58},{58,59},{59,60},{60,61},{61,62},{62,63},
    /* vertical (row, col) -> (row+1, col) */
    {0,8},{1,9},{2,10},{3,11},{4,12},{5,13},{6,14},{7,15},
    {8,16},{9,17},{10,18},{11,19},{12,20},{13,21},{14,22},{15,23},
    {16,24},{17,25},{18,26},{19,27},{20,28},{21,29},{22,30},{23,31},
    {24,32},{25,33},{26,34},{27,35},{28,36},{29,37},{30,38},{31,39},
    {32,40},{33,41},{34,42},{35,43},{36,44},{37,45},{38,46},{39,47},
    {40,48},{41,49},{42,50},{43,51},{44,52},{45,53},{46,54},{47,55},
    {48,56},{49,57},{50,58},{51,59},{52,60},{53,61},{54,62},{55,63}
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x5350544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (H != 0 || C < 1 || C > 256 || d != 64 || E != 112) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 20L + 4L * ((long)d * 256 * C + C + (long)E * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * C;
    const float *W_edge = b1 + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *z1 = malloc(sizeof(float) * d);  /* per-pixel encoded values */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Linear part: accumulate T[j][xi[j]][c] into score[c] */
        for (int c = 0; c < C; c++) score[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            z1[j] = t[0]; /* not used directly, but we need the encoded value for pairwise */
            for (int c = 0; c < C; c++) score[c] += t[c];
        }
        /* Pairwise interactions: for each edge, add W_edge[e][c] * z1[u] * z1[v] */
        for (int e = 0; e < E; e++) {
            int u = edges[e][0], v = edges[e][1];
            float prod = z1[u] * z1[v];
            const float *we = W_edge + (long)e * C;
            for (int c = 0; c < C; c++) score[c] += prod * we[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```