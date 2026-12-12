```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing). The Adult dataset consists of 14 features already quantized into 256 bins (ordinal as quantiles, categorical as indices), which matches the multinomial Naive Bayes assumption perfectly. It requires only a single pass over the training data to collect counts, is deterministic, and at inference computes 2×14 additions and a comparison per item – far cheaper than label-linear’s dot products. If dev accuracy falls below 0.85 or instruction count exceeds label-linear’s ~720 Ir/item, the approach fails.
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
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    V = 256

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    alphas = [0.1, 0.5, 1.0, 2.0]
    best_alpha, best_acc = 1.0, -1.0

    for alpha in alphas:
        count_y = np.zeros(C, np.int64)
        count_yx = np.zeros((C, d, V), np.int64)
        for i in range(len(y_tr)):
            c = y_tr[i]
            count_y[c] += 1
            for j in range(d):
                count_yx[c, j, X_tr[i, j]] += 1

        log_prior = np.log((count_y + alpha) / (count_y.sum() + C * alpha))
        log_lik = np.log((count_yx + alpha) / (count_y[:, None, None] + V * alpha))

        correct = 0
        for i in range(len(y_va)):
            scores = log_prior.copy()
            for c in range(C):
                for j in range(d):
                    scores[c] += log_lik[c, j, X_va[i, j]]
            if np.argmax(scores) == y_va[i]:
                correct += 1
        acc = correct / len(y_va)
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # Retrain on all data with best alpha
    count_y = np.zeros(C, np.int64)
    count_yx = np.zeros((C, d, V), np.int64)
    for i in range(n):
        c = y[i]
        count_y[c] += 1
        for j in range(d):
            count_yx[c, j, X[i, j]] += 1

    log_prior = np.log((count_y + best_alpha) / (count_y.sum() + C * best_alpha))
    log_lik = np.log((count_yx + best_alpha) / (count_y[:, None, None] + V * best_alpha))

    magic = 0x4E424159  # 'NABY'
    out = struct.pack("<IIII", magic, C, d, V)
    out += log_prior.astype(np.float32).tobytes()
    out += log_lik.astype(np.float32).tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C != 2 || d != 14 || V != 256) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 16 + (size_t)C * sizeof(float) + (size_t)C * d * V * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_lik = (const float *)(log_prior + C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float s0 = log_prior[0], s1 = log_prior[1];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            s0 += log_lik[(0 * d + j) * V + v];
            s1 += log_lik[(1 * d + j) * V + v];
        }
        unsigned char best = (s1 > s0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```