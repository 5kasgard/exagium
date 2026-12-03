```hypothesis
Family: label-nb (Naive Bayes with per-pixel categorical distributions).
Why: Optdigits pixels are low-resolution counts (0-16); modeling each pixel's class-conditional distribution independently captures non-linearities that linear models miss, while remaining extremely fast (O(d*C) adds).
Failure mode: If accuracy on dev is ≤0.9613 (label-linear) or inference cost exceeds label-linear, the family does not improve on the baseline.
```

```python
import json, struct, sys
import numpy as np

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
    d = card["input"]["bytes"]
    V = 17  # pixel values 0..16
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    best_alpha = 1.0
    best_acc = -1.0
    for alpha in [0.1, 0.5, 1.0, 2.0]:
        class_counts = np.zeros(C, dtype=np.float64)
        feat_counts = np.zeros((C, d, V), dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            class_counts[c] = mask.sum()
            if class_counts[c] == 0:
                continue
            Xc = X_train[mask]
            for j in range(d):
                vals = Xc[:, j]
                np.add.at(feat_counts[c, j], vals, 1)
        feat_counts += alpha
        log_prob = np.log(feat_counts / feat_counts.sum(axis=2, keepdims=True))
        log_prior = np.log(class_counts / class_counts.sum())
        correct = 0
        for i in range(X_tune.shape[0]):
            x = X_tune[i]
            sc = log_prior.copy()
            for c in range(C):
                for j in range(d):
                    v = x[j]
                    sc[c] += log_prob[c, j, v]
            pred = np.argmax(sc)
            if pred == y_tune[i]:
                correct += 1
        acc = correct / X_tune.shape[0]
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha
    # retrain on all data
    class_counts = np.zeros(C, dtype=np.float64)
    feat_counts = np.zeros((C, d, V), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        class_counts[c] = mask.sum()
        Xc = X[mask]
        for j in range(d):
            vals = Xc[:, j]
            np.add.at(feat_counts[c, j], vals, 1)
    feat_counts += best_alpha
    log_prob = np.log(feat_counts / feat_counts.sum(axis=2, keepdims=True))
    log_prior = np.log(class_counts / class_counts.sum())
    magic = 0x4E424159
    out = struct.pack("<4i", magic, C, d, V)
    out += log_prior.astype("<f4").tobytes()
    out += log_prob.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C < 1 || C > 256 || d < 1 || V != 17) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * C + 4L * C * d * V;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                if (v >= V) v = V - 1;
                score += log_prob[((long)c * d + j) * V + v];
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```