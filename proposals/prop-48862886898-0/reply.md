```hypothesis
Family: label-booststump (one-vs-all AdaBoost with decision stumps).
Why: Optdigits pixels (0-16) have non-linear class boundaries; stumps model interactions via weighted voting. Inference is ~400 integer compares + adds per item, faster than linear's 640 float adds. Fixed T=40 stumps/class chosen from prior knowledge.
Failure mode: If accuracy ≤ label-linear (0.9613) or inference cost ≥ label-linear, the hypothesis is falsified.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
T = 40  # stumps per class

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
    C = card["classes"]

    all_stumps = []

    for c in range(C):
        labels = np.where(y == c, 1.0, -1.0).astype(np.float64)
        weights = np.ones(n, dtype=np.float64) / n
        class_stumps = []

        for _ in range(T):
            best_err = 1.0
            best_feat = 0
            best_thresh = 0

            for feat in range(d):
                x_feat = X[:, feat].astype(np.float64)
                pred = (x_feat[:, None] > np.arange(16, dtype=np.float64)) * 2.0 - 1.0
                errs = np.sum(weights[:, None] * (pred != labels[:, None]), axis=0)
                min_idx = int(np.argmin(errs))
                if errs[min_idx] < best_err:
                    best_err = errs[min_idx]
                    best_feat = feat
                    best_thresh = min_idx

            best_pred = (X[:, best_feat] > best_thresh).astype(np.float64) * 2.0 - 1.0

            if best_err <= 1e-10:
                alpha = 10.0
            elif best_err >= 1.0 - 1e-10:
                alpha = -10.0
            else:
                alpha = 0.5 * math.log((1.0 - best_err) / best_err)

            weights *= np.exp(-alpha * labels * best_pred)
            weights /= np.sum(weights)

            class_stumps.append((best_feat, best_thresh, alpha))

        all_stumps.append(class_stumps)

    magic = 0x4253544D
    header = struct.pack("<4i", magic, T, C, d)
    out = bytearray(header)
    for c in range(C):
        for feat, thresh, alpha in all_stumps[c]:
            out += struct.pack("<BBf", feat, thresh, alpha)

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4253544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int T = hd[1], C = hd[2], d = hd[3];
    if (C < 1 || C > 256 || T < 0 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + (long)C * T * 6;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *stumps = wb + 16;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[10] = {0};
        for (int c = 0; c < C; c++) {
            unsigned char *cls_stumps = stumps + c * T * 6;
            for (int t = 0; t < T; t++) {
                unsigned char feat = cls_stumps[t*6 + 0];
                unsigned char thresh = cls_stumps[t*6 + 1];
                float alpha;
                memcpy(&alpha, cls_stumps + t*6 + 2, 4);
                float pred = (xi[feat] > thresh) ? 1.0f : -1.0f;
                scores[c] += alpha * pred;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```