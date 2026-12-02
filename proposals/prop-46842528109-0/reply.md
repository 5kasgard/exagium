```hypothesis
Family: label-nbayes (Naive Bayes with Laplace smoothing on ordinal pixel values).
Why: Optdigits pixels are conditionally independent enough for Naive Bayes to work well; it's extremely fast at inference (only additions) and has few hyperparameters (smoothing alpha). Tuning alpha on the last 20% of train should yield >0.96 accuracy, beating label-linear (0.9613) at a fraction of the CPU cost.
Failure: If dev accuracy is below 0.95, the independence assumption is too violated for this dataset.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]
MAGIC = 0x4E424159  # "NBAY" in little-endian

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
    V = int(X.max()) + 1  # values 0..max

    # Tuning split: last 20%
    tune_size = max(1, int(0.2 * n))
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    best_alpha = ALPHAS[0]
    best_acc = -1.0
    for alpha in ALPHAS:
        class_counts = np.bincount(y_train, minlength=C).astype(np.float64)
        log_prior = np.log(class_counts / class_counts.sum())
        feat_counts = np.zeros((C, d, V), dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            if mask.any():
                for j in range(d):
                    vals = X_train[mask, j]
                    np.add.at(feat_counts[c, j], vals, 1)
        log_probs = np.log((feat_counts + alpha) / (class_counts[:, None, None] + alpha * V))
        scores = np.zeros((len(y_tune), C), dtype=np.float64)
        for c in range(C):
            scores[:, c] = log_prior[c]
            for j in range(d):
                scores[:, c] += log_probs[c, j, X_tune[:, j]]
        acc = (scores.argmax(axis=1) == y_tune).mean()
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # Retrain on full data
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log(class_counts / class_counts.sum())
    feat_counts = np.zeros((C, d, V), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            for j in range(d):
                vals = X[mask, j]
                np.add.at(feat_counts[c, j], vals, 1)
    log_probs = np.log((feat_counts + best_alpha) / (class_counts[:, None, None] + best_alpha * V))

    out = struct.pack("<4i", MAGIC, d, C, V)
    out += log_prior.astype(np.float32).tobytes()
    out += log_probs.astype(np.float32).tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    uint32_t magic = hd[0];
    int d = hd[1], C = hd[2], V = hd[3];
    if (magic != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (C < 1 || C > 256 || d < 1 || V < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C + 4L * C * d * V;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(wb + 16);
    const float *log_probs = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= V) v = V - 1;
            for (int c = 0; c < C; c++) {
                scores[c] += log_probs[((long)c * d + j) * V + v];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```