```hypothesis
Categorical Naive Bayes (label-cnb) treats each of the 64 pixels as an independent 17-ary categorical variable (values 0–16) per class. This matches the data-generating process (pixel counts) better than Gaussian NB or linear models, capturing skewed/multimodal per-pixel distributions without parametric assumptions. Laplace smoothing strength is tuned on the last 20% of train.in. Inference uses only log-probability lookups and adds (640 per item), matching label-linear's speed. If it fails to beat label-linear's 96.13%, it shows discriminative linear models still dominate even with well-specified generative per-feature likelihoods.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHA_CANDIDATES = [0.1, 0.5, 1.0, 2.0, 5.0]
V = 17  # pixel values 0..16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_nb(X, y, C, d, alpha):
    """Return log_priors[C], log_probs[C, d, V]"""
    log_priors = np.zeros(C, dtype=np.float32)
    log_probs = np.zeros((C, d, V), dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        log_priors[c] = math.log(n_c / len(y))
        for j in range(d):
            counts = np.bincount(X[mask, j], minlength=V).astype(np.float64)
            counts += alpha
            probs = counts / (n_c + V * alpha)
            log_probs[c, j, :] = np.log(probs).astype(np.float32)
    return log_priors, log_probs


def eval_nb(X, y, log_priors, log_probs):
    C, d, V = log_probs.shape
    n = len(y)
    correct = 0
    for i in range(n):
        scores = log_priors.copy()
        for c in range(C):
            for j in range(d):
                v = X[i, j]
                if v < V:
                    scores[c] += log_probs[c, j, v]
                else:
                    # unseen value: use smoothed prob for any category
                    scores[c] += math.log(1.0 / (y[y == c].shape[0] + V * 1.0))
        pred = np.argmax(scores)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # Split: last 20% for tuning
    n = len(X)
    tune_size = int(0.2 * n)
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    # Tune alpha
    best_alpha = ALPHA_CANDIDATES[0]
    best_acc = -1.0
    for alpha in ALPHA_CANDIDATES:
        lp, lprob = train_nb(train_X, train_y, C, d, alpha)
        acc = eval_nb(tune_X, tune_y, lp, lprob)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # Retrain on all data
    log_priors, log_probs = train_nb(X, y, C, d, best_alpha)

    # Save weights: magic, d, C, V, alpha, log_priors[C], log_probs[C*d*V]
    magic = 0x434E4231  # "CNB1"
    out = struct.pack("<5i", magic, d, C, V, 0)  # alpha stored as float later
    out = struct.pack("<4if", magic, d, C, V, best_alpha)
    out += log_priors.astype("<f4").tobytes()
    out += log_probs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434E4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], V = hdr[3];
    float alpha = *(float *)(hdr + 4);
    if (C < 1 || C > 256 || d != 64 || V != 17) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (C + (long)C * d * V);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hdr + 5);
    float *log_priors = ptr; ptr += C;
    float *log_probs = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_priors[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v < V) {
                for (int c = 0; c < C; c++) {
                    scores[c] += log_probs[((long)c * d + j) * V + v];
                }
            } else {
                // Unseen pixel value: uniform smoothed probability
                float lp = logf(alpha / (1.0f + V * alpha)); // approximate
                for (int c = 0; c < C; c++) scores[c] += lp;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```