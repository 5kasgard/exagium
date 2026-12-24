```hypothesis
Family: label-featlog — hand-crafted anomaly features (robust median residuals, spike counts,
8-block mean jumps, half-window zero-crossing counts for frequency shifts) feeding a class-weighted
logistic regression. Why: the anomalies are injected, strong, and structured (spike / level shift /
frequency change), so ~18 integer features computed identically in numpy and C should separate them
far better than a per-byte linear table, which must learn such statistics from scratch. Cost per item
is tiny (sort of 64 bytes + 18 multiply-adds), well below any MLP. A validation run that shows dev
accuracy at or below label-linear (~majority + 3-4 pts) or heavy confusion on frequency-change windows
would show the feature set is inadequate.
```

```python
"""label-featlog: hand-crafted anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, full-batch GD, no RNG)
Features are pure integer statistics of the 64-byte window, computed identically in infer.c.
Weights file: int32 magic 0x46414C31, int32 K, int32 C, float32 W[K][C], float32 b[C]
(the stored W,b already fold in standardization by train-set feature mean/sd)."""
import json, struct, sys
import numpy as np

K = 18
LR, ITERS, L2 = 0.5, 4000, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n,64) uint8 -> (n,K) int64 features. Mirrors infer.c exactly (integer ops, lower median)."""
    n, d = X.shape
    v = X.astype(np.int64)
    s = np.sort(v, axis=1)
    med = s[:, d // 2 - 1]                      # lower median
    dev = np.abs(v - med[:, None])
    f1 = dev.max(1)
    dev2 = dev.copy()
    dev2[np.arange(n)[:, None], dev.argmax(1)] = -1
    f2 = dev2.max(1)
    f3 = (dev > 16).sum(1)
    f4 = (dev > 40).sum(1)
    blocks = v.reshape(n, 8, 8).sum(2)          # block sums
    f5 = np.abs(blocks[:, 1:] - blocks[:, :-1]).max(1)
    sm = v - med[:, None]
    sgn = np.where(sm < 0, -1, np.where(sm > 0, 1, 0))
    prod = sgn[:, :-1] * sgn[:, 1:]
    cross = (prod < 0) & (sgn[:, :-1] != 0) & (sgn[:, 1:] != 0)
    f6 = cross[:, :d // 2 - 1].sum(1)
    f7 = cross[:, d // 2:].sum(1)
    f8 = np.abs(v[:, 1:] - v[:, :-1]).max(1)
    f9_16 = blocks
    f17 = np.abs(blocks[:, :4].sum(1) - blocks[:, 4:].sum(1))
    return np.column_stack([med, f1, f2, f3, f4, f5, f6, f7, f8, f9_16, f17]).astype(np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, k = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    # class weights to counter imbalance (accuracy metric, but positives are rare and important)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = np.where(cnt > 0, (cnt.sum() / max(C, 1)) / np.maximum(cnt, 1), 1.0)
    W = np.zeros((k, C)); b = np.zeros(C)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    sw = cw[y]
    for _ in range(ITERS):
        Sc = Z @ W + b
        Sc -= Sc.max(1, keepdims=True)
        P = np.exp(Sc); P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None]
        gW = Z.T @ G / n + L2 * W
        gb = G.sum(0) / n
        W -= LR * gW; b -= LR * gb
    # fold standardization into weights: score = W^T (x-mu)/sd + b
    Wf = (W / sd[:, None]).astype(np.float32)
    bf = (b - (W / sd[:, None] * mu[:, None]).sum(0)).astype(np.float32)
    out = struct.pack("<3i", 0x46414C31, k, C) + Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Features (integer, identical to train.py): lower median of the 64 bytes, max/2nd-max |dev from med|,
 * counts dev>16 / dev>40, max adjacent 8-block sum difference, zero-crossing counts of (v-med) in each
 * half, max adjacent-sample jump, the 8 block sums, |first-half sum - second-half sum|.
 * Weights: int32 magic 0x46414C31, int32 K, int32 C, float32 W[K][C], float32 b[C]. Output: 1 byte class. */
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define D 64
#define BLK 8

static void features(const unsigned char *xb, float *fv, int K) {
    int64_t v[D], s[D], med, dev[D], blocks[BLK];
    for (int i = 0; i < D; i++) { v[i] = xb[i]; s[i] = xb[i]; }
    qsort(s, D, sizeof(int64_t), cmp_i64);
    med = s[D / 2 - 1]; /* lower median */
    int64_t max1 = -1, max2 = -1, maxjump = 0, bi1 = 0, bi2 = 0;
    int c16 = 0, c40 = 0;
    for (int i = 0; i < D; i++) {
        dev[i] = v[i] - med; if (dev[i] < 0) dev[i] = -dev[i];
        if (dev[i] > max1) { max2 = max1; max1 = dev[i]; } else if (dev[i] > max2) max2 = dev[i];
        if (dev[i] > 16) c16++;
        if (dev[i] > 40) c40++;
        blocks[i / BLK] += v[i];
        if (i) { int64_t j = v[i] - v[i-1]; if (j < 0) j = -j; if (j > maxjump) maxjump = j; }
    }
    int64_t maxblock = 0;
    for (int b = 1; b < BLK; b++) {
        int64_t dff = blocks[b] - blocks[b-1]; if (dff < 0) dff = -dff;
        if (dff > maxblock) maxblock = dff;
    }
    int64_t cross1 = 0, cross2 = 0;
    for (int i = 0; i + 1 < D; i++) {
        if (dev[i] > 0 && dev[i+1] > 0) { /* both nonzero deviation */
            int64_t sg1 = v[i] < med ? -1 : 1, sg2 = v[i+1] < med ? -1 : 1;
            if (sg1 * sg2 < 0) {
                if (i < D / 2 - 1) cross1++;
                else if (i >= D / 2) cross2++;
            }
        }
    }
    int64_t hl = 0, hr = 0;
    for (int b = 0; b < BLK; b++) { if (b < BLK / 2) hl += blocks[b]; else hr += blocks[b]; }
    int64_t hld = hl - hr; if (hld < 0) hld = -hld;
    int64_t fs[18] = {med, max1, max2, c16, c40, maxblock, cross1, cross2, maxjump,
                      blocks[0], blocks[1], blocks[2], blocks[3], blocks[4], blocks[5], blocks[6], blocks[7], hld};
    for (int i = 0; i < K && i < 18; i++) fv[i] = (float)fs[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, K, C;
    memcpy(&magic, wb, 4); memcpy(&K, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46414C31 || K < 1 || K > 64 || C < 1 || C > 256 ||
        nw != 12 + 4L * K * C + 4L * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 12), *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fv = malloc(sizeof(float) * K), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, fv, K);
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < K; j++) s += fv[j] * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```