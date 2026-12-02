```hypothesis
Gradient-boosted decision stumps (depth-1 trees) on raw byte features. Each stump splits one feature:
threshold for ordinal, equality for categorical. Captures non-linearities and pairwise interactions
that linear models miss. Inference is ~100 feature comparisons + adds, faster than linear's 14×256
lookups. Fails if 100 stumps at lr=0.1 don't exceed 0.8524 dev accuracy or if inference cost
exceeds label-linear.
```

```python
import json, struct, sys
import numpy as np

SEED, LR, NUM_STUMPS = 1, 0.1, 100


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n, d = X.shape
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    # Initial bias = log-odds of prior
    p = y.mean()
    bias = np.log(p / (1 - p)) if 0 < p < 1 else 0.0
    F = np.full(n, bias, dtype=np.float32)

    stumps = []  # (feat_idx, is_cat, thresh, left_val, right_val)

    for _ in range(NUM_STUMPS):
        p = sigmoid(F)
        g = p - y          # gradient
        h = p * (1 - p)    # hessian
        total_g, total_h = g.sum(), h.sum()

        best_gain = -np.inf
        best_feat = best_cat = best_thresh = 0
        best_left = best_right = 0.0

        for j in range(d):
            xj = X[:, j]
            if types[j] == "ordinal":
                # Bincount over 256 bins, then cumsum for thresholds 0..254
                sum_g = np.bincount(xj, weights=g, minlength=256)
                sum_h = np.bincount(xj, weights=h, minlength=256)
                cum_g = np.cumsum(sum_g)
                cum_h = np.cumsum(sum_h)
                # threshold t splits at bins <=t vs >t; t in 0..254
                left_g, left_h = cum_g[:255], cum_h[:255]
                right_g, right_h = total_g - left_g, total_h - left_h
                mask = (left_h > 0) & (right_h > 0)
                if not mask.any():
                    continue
                gain = np.full(255, -np.inf, dtype=np.float32)
                gain[mask] = (left_g[mask]**2 / left_h[mask] +
                              right_g[mask]**2 / right_h[mask] -
                              total_g**2 / total_h)
                idx = int(np.argmax(gain))
                if gain[idx] > best_gain:
                    best_gain = gain[idx]
                    best_feat, best_cat, best_thresh = j, 0, idx
                    best_left = left_g[idx] / left_h[idx]
                    best_right = right_g[idx] / right_h[idx]
            else:
                # Categorical: split on ==v vs !=v for v in 0..255
                sum_g = np.bincount(xj, weights=g, minlength=256)
                sum_h = np.bincount(xj, weights=h, minlength=256)
                left_g, left_h = sum_g, sum_h
                right_g, right_h = total_g - left_g, total_h - left_h
                mask = (left_h > 0) & (right_h > 0)
                if not mask.any():
                    continue
                gain = np.full(256, -np.inf, dtype=np.float32)
                gain[mask] = (left_g[mask]**2 / left_h[mask] +
                              right_g[mask]**2 / right_h[mask] -
                              total_g**2 / total_h)
                idx = int(np.argmax(gain))
                if gain[idx] > best_gain:
                    best_gain = gain[idx]
                    best_feat, best_cat, best_thresh = j, 1, idx
                    best_left = left_g[idx] / left_h[idx]
                    best_right = right_g[idx] / right_h[idx]

        # Apply stump
        stumps.append((best_feat, best_cat, best_thresh, best_left, best_right))
        xj = X[:, best_feat]
        if best_cat:
            leaf = np.where(xj == best_thresh, best_left, best_right)
        else:
            leaf = np.where(xj <= best_thresh, best_left, best_right)
        F += LR * leaf

    # Write weights.bin
    # Magic: 0x5354554D ('STUM'), d, num_stumps, C, bias, then per stump: u8,u8,u8,u8, f4,f4
    out = struct.pack("<4If", 0x5354554D, d, NUM_STUMPS, C, bias)
    for feat, cat, thresh, left, right in stumps:
        out += struct.pack("<4B2f", feat, cat, thresh, 0, left, right)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Gradient-boosted decision stumps for label tasks: ./infer weights.bin in.rec N
 * Weights format: magic 0x5354554D, d, num_stumps, C, bias; then per stump:
 *   u8 feat, u8 is_cat, u8 thresh, u8 pad; f4 left, f4 right.
 * Input record: d bytes. Output: 1 byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x5354554D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], S = hd[2], C = hd[3];
    if (C != 2 || d < 1 || S < 1) { fprintf(stderr, "bad header\n"); return 3; }
    float bias = *(float *)(hd + 4);
    unsigned char *st = wb + 20;
    long need = 20L + (long)S * 16;
    if (nw != need) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, need); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float sum = bias;
        for (int s = 0; s < S; s++) {
            int feat = st[0];
            int is_cat = st[1];
            int thresh = st[2];
            float left = *(float *)(st + 4);
            float right = *(float *)(st + 8);
            st += 16;
            unsigned char v = xi[feat];
            sum += (is_cat ? (v == thresh) : (v <= thresh)) ? left : right;
        }
        unsigned char cls = (sum > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```