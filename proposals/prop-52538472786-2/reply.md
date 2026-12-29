```hypothesis
label-diff-linear: logistic regression on z-scored raw bytes plus z-scored first differences. Anomalies (spike, level shift, frequency change) create localized inter-sample deviations that per-byte table models ignore; differences expose them directly while staying very cheap to evaluate. If dev accuracy is not clearly above the majority floor and below label-linear, the family does not work.
```

```python
import json, struct, sys
import numpy as np

MAGIC = 0x44494644  # "DIFF"
L2 = 1e-4
LR_CANDIDATES = [0.01, 0.05, 0.1]
EPOCH_CANDIDATES = [1000, 2000, 4000]


def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit(X, y, lr, epochs, l2):
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        r = p - y
        grad = (X.T @ r) / n + l2 * w
        gb = r.mean()
        w -= lr * grad
        b -= lr * gb
    return w, b


def accuracy(X, y, w, b):
    pred = (sigmoid(X @ w + b) >= 0.5).astype(np.int64)
    return np.mean(pred == y.astype(np.int64))


def main():
    card = json.load(open(sys.argv[1]))
    dbytes = int(card["input"]["bytes"])
    Xraw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, dbytes)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = Xraw.shape[0]

    split = int(round(n * 0.8))
    Xtr_raw = Xraw[:split]
    ytr = y[:split]
    Xva_raw = Xraw[split:]
    yva = y[split:]

    mu_b = Xtr_raw.mean(axis=0)
    sd_b = Xtr_raw.std(axis=0)
    sd_b[sd_b == 0] = 1.0
    Dtr = np.diff(Xtr_raw.astype(np.float64), axis=1)
    mu_d = Dtr.mean(axis=0)
    sd_d = Dtr.std(axis=0)
    sd_d[sd_d == 0] = 1.0

    def make_feats(raw, mb, sdb, md, sdd):
        zb = (raw.astype(np.float64) - mb) / sdb
        dd = np.diff(raw.astype(np.float64), axis=1)
        zd = (dd - md) / sdd
        return np.concatenate([zb, zd], axis=1)

    Xtr = make_feats(Xtr_raw, mu_b, sd_b, mu_d, sd_d)
    Xva = make_feats(Xva_raw, mu_b, sd_b, mu_d, sd_d)

    best = None
    for lr in LR_CANDIDATES:
        for ep in EPOCH_CANDIDATES:
            w, b = fit(Xtr, ytr, lr, ep, L2)
            a = accuracy(Xva, yva, w, b)
            if best is None or a > best[0]:
                best = (a, lr, ep)

    _, lr, ep = best

    mu_b = Xraw.mean(axis=0)
    sd_b = Xraw.std(axis=0)
    sd_b[sd_b == 0] = 1.0
    D = np.diff(Xraw.astype(np.float64), axis=1)
    mu_d = D.mean(axis=0)
    sd_d = D.std(axis=0)
    sd_d[sd_d == 0] = 1.0

    X = make_feats(Xraw, mu_b, sd_b, mu_d, sd_d)
    w, b = fit(X, y, lr, ep, L2)

    nfeat = X.shape[1]
    means = np.concatenate([mu_b, mu_d]).astype("<f4")
    stds = np.concatenate([sd_b, sd_d]).astype("<f4")
    w32 = w.astype("<f4")

    out = struct.pack("<4i", MAGIC, dbytes, nfeat, 2)
    out += means.tobytes()
    out += stds.tobytes()
    out += w32.tobytes()
    out += struct.pack("<f", float(b))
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44494644) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 127 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (3L * nfeat + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *means = (const float *)(hd + 4);
    const float *stds = means + nfeat;
    const float *w = stds + nfeat;
    float b = w[nfeat];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * (size_t)nfeat);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            feat[j] = (v - means[j]) / stds[j];
        }
        for (int j = 0; j < d - 1; j++) {
            float diff = (float)(xi[j + 1] - xi[j]);
            feat[d + j] = (diff - means[d + j]) / stds[d + j];
        }
        double score = (double)b;
        for (int f = 0; f < nfeat; f++) score += (double)w[f] * (double)feat[f];
        unsigned char out = (score > 0.0) ? (unsigned char)1 : (unsigned char)0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```