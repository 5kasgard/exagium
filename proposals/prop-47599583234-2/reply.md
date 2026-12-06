```hypothesis
Propose a Naive Bayes family (label-nb) that models each feature independently per class using 256-bin histograms with Laplace smoothing. The Adult input features are already quantized (ordinal as quantile bins, categorical as indices), making multinomial Naive Bayes a natural fit. It captures non-linear univariate relationships, has O(d*C) inference cost (d=14, C=2), and a tiny model (~29 KB). Smoothing strength is tuned on the last 20% of train.in. If dev accuracy does not exceed label-linear's 0.8524, the hypothesis fails.
```
```python
import json, struct, sys
import numpy as np

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_nb(X, y, d, C, alpha):
    n = X.shape[0]
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log(class_counts / n)
    counts = np.zeros((C, d, 256), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if np.any(mask):
            Xc = X[mask]
            for j in range(d):
                counts[c, j] = np.bincount(Xc[:, j], minlength=256)
    counts += alpha
    totals = counts.sum(axis=2, keepdims=True)
    probs = counts / totals
    log_prob = np.log(probs)
    return log_prior, log_prob

def evaluate_nb(X, y, log_prior, log_prob, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        scores[:, c] = log_prior[c]
        for j in range(X.shape[1]):
            scores[:, c] += log_prob[c, j, X[:, j]]
    preds = np.argmax(scores, axis=1)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Tuning split: last 20%
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    best_alpha = 1.0
    best_acc = -1.0
    for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
        log_prior, log_prob = compute_nb(train_X, train_y, d, C, alpha)
        acc = evaluate_nb(tune_X, tune_y, log_prior, log_prob, C)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # Retrain on all data
    log_prior, log_prob = compute_nb(X, y, d, C, best_alpha)

    # Write weights.bin: magic, d, C, reserved, alpha, log_prior[C], log_prob[C*d*256]
    magic = 0x4E424C31  # 'NBL1'
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d, C, 0))
        f.write(np.float32(best_alpha).tobytes())
        f.write(log_prior.astype(np.float32).tobytes())
        f.write(log_prob.astype(np.float32).tobytes())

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
    if (hd[0] != 0x4E424C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected d or C\n"); return 3; }
    long expected = 16 + 4 + (long)C * 4 + (long)C * d * 256 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float *log_prior = ptr + 1;           // skip alpha
    float *log_prob = ptr + 1 + C;        // C * d * 256

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        scores[0] = log_prior[0];
        scores[1] = log_prior[1];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            scores[0] += log_prob[0 * d * 256 + j * 256 + v];
            scores[1] += log_prob[1 * d * 256 + j * 256 + v];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```