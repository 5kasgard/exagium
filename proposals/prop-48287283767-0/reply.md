```hypothesis
Family: label-dqda (Diagonal Quadratic Discriminant Analysis). Digits have class-specific variances (e.g., "1" is sparse, "8" is dense); diagonal QDA models this with per-class per-feature variances while staying linear in the number of parameters (10*64*2). Implemented as precomputed per-value score tables for 0..255, inference requires only 640 float adds per item (10 classes * 64 features), far fewer instructions than label-linear's 5058 Ir/item. Expected dev accuracy > 0.9613 (label-linear) and approaching 0.977 (label-mlp16). If dev accuracy ≤ 0.9613, the diagonal assumption is insufficient and off-diagonal covariances or non-linearities are needed.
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

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    d = card["input"]["bytes"]
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)

    # Tuning split: last 20% in file order
    n_tune = n // 5
    if n_tune == 0:
        n_tune = 1
    tr = slice(0, n - n_tune)
    te = slice(n - n_tune, n)

    X_tr, y_tr = X[tr], y[tr]
    X_te, y_te = X[te], y[te]

    candidates = [1e-3, 1e-2, 0.1, 1.0]
    best_floor = candidates[0]
    best_acc = -1.0

    for floor in candidates:
        log_prior = np.zeros(C, np.float32)
        means = np.zeros((C, d), np.float32)
        vars_ = np.zeros((C, d), np.float32)
        for c in range(C):
            mask = (y_tr == c)
            n_c = mask.sum()
            if n_c == 0:
                log_prior[c] = -1e9
                means[c] = 0.0
                vars_[c] = 1.0
                continue
            log_prior[c] = np.log(n_c / len(y_tr))
            Xc = X_tr[mask].astype(np.float32)
            means[c] = Xc.mean(axis=0)
            vars_[c] = Xc.var(axis=0) + floor

        const = -0.5 * np.log(2.0 * np.pi * vars_)
        inv_var = 1.0 / vars_
        v_arr = np.arange(256, dtype=np.float32)
        diff = v_arr - means[:, :, None]
        table = const[:, :, None] - 0.5 * diff * diff * inv_var[:, :, None]
        table = table.astype(np.float32)

        correct = 0
        for i in range(len(X_te)):
            x = X_te[i]
            scores = log_prior.copy()
            for c in range(C):
                scores[c] += table[c, np.arange(d), x].sum()
            if np.argmax(scores) == y_te[i]:
                correct += 1
        acc = correct / len(X_te)
        if acc > best_acc:
            best_acc = acc
            best_floor = floor

    # Retrain on full data
    log_prior = np.zeros(C, np.float32)
    means = np.zeros((C, d), np.float32)
    vars_ = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        if n_c == 0:
            log_prior[c] = -1e9
            means[c] = 0.0
            vars_[c] = 1.0
            continue
        log_prior[c] = np.log(n_c / n)
        Xc = X[mask].astype(np.float32)
        means[c] = Xc.mean(axis=0)
        vars_[c] = Xc.var(axis=0) + best_floor

    const = -0.5 * np.log(2.0 * np.pi * vars_)
    inv_var = 1.0 / vars_
    v_arr = np.arange(256, dtype=np.float32)
    diff = v_arr - means[:, :, None]
    table = const[:, :, None] - 0.5 * diff * diff * inv_var[:, :, None]
    table = table.astype(np.float32)

    magic = 0x41445144  # 'DQDA' little-endian
    out = struct.pack("<3i", magic, d, C)
    out += log_prior.astype("<f4").tobytes()
    out += table.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x41445144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * C + 4L * C * d * 256;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 3);
    const float *table = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_prior[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += table[((long)c * d + j) * 256 + v];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```