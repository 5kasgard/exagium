```hypothesis
Propose label-nb: Categorical Naive Bayes with Laplace smoothing per pixel (17 values). 
Optdigits pixels are counts 0..16; modeling each pixel independently as categorical fits the data generation. 
Inference is only table lookups and additions (O(d*C)), so CPU cost should be very low. 
If dev accuracy does not exceed label-linear (0.9613), the independence assumption is too strong for this task.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]  # smoothing candidates
V = 17  # pixel values 0..16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.frombuffer(b"".join(records(sys.argv[3])), dtype=np.uint8)
    n = X.shape[0]
    split = int(0.8 * n)  # last 20% for tuning
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    best_alpha = 1.0
    best_acc = -1.0

    for alpha in ALPHAS:
        counts = np.zeros((C, d, V), dtype=np.int64)
        for c in range(C):
            mask = (y_tr == c)
            if not mask.any():
                continue
            Xc = X_tr[mask]
            for j in range(d):
                counts[c, j] = np.bincount(Xc[:, j], minlength=V)
        class_counts = np.array([(y_tr == c).sum() for c in range(C)], dtype=np.int64)
        log_prior = np.log(class_counts / class_counts.sum())
        log_lik = np.log((counts + alpha) / (class_counts[:, None, None] + alpha * V))
        # evaluate on tuning set
        scores = log_prior[None, :] + np.sum(log_lik[:, X_te.T, np.arange(d)], axis=2).T
        preds = np.argmax(scores, axis=1)
        acc = (preds == y_te).mean()
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on full data
    counts = np.zeros((C, d, V), dtype=np.int64)
    for c in range(C):
        mask = (y == c)
        if not mask.any():
            continue
        Xc = X[mask]
        for j in range(d):
            counts[c, j] = np.bincount(Xc[:, j], minlength=V)
    class_counts = np.array([(y == c).sum() for c in range(C)], dtype=np.int64)
    log_prior = np.log(class_counts / class_counts.sum())
    log_lik = np.log((counts + best_alpha) / (class_counts[:, None, None] + best_alpha * V))

    magic = 0x4E424C31  # "NBL1"
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", magic, C, d, V, 0))
        f.write(log_prior.astype(np.float32).tobytes())
        f.write(log_lik.astype(np.float32).tobytes())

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V != 17) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * C + 4L * C * d * V;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *log_prior = (float *)(hd + 5);
    float *log_lik = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= V) { fprintf(stderr, "value %d out of range at feature %d\n", v, j); return 3; }
            for (int c = 0; c < C; c++) {
                scores[c] += log_lik[((long)c * d + j) * V + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```