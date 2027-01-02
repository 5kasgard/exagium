```hypothesis
Prototype classifier (label-proto): learn per-class k-means prototypes on z-scored pixels. Optdigits has tight class clusters; a small set of prototypes (5–10 per class) should match the 0.9854 accuracy of earlier proto runs at ~5k Ir/item (far below gbdt's 41k). Failure would be accuracy <0.97 or Ir/item >15k.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_K = 10
KM_ITER = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(Xc, K, rng):
    n = Xc.shape[0]
    if n <= K:
        cents = Xc.copy()
        if n < K:
            extra = rng.uniform(Xc.min(0), Xc.max(0), (K - n, Xc.shape[1]))
            cents = np.vstack([cents, extra])
        return cents
    idx = rng.choice(n, K, replace=False)
    cents = Xc[idx].copy()
    for _ in range(KM_ITER):
        dists = ((Xc[:, None, :] - cents[None, :, :]) ** 2).sum(2)
        assign = dists.argmin(1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += Xc[i]
            counts[c] += 1
        for k in range(K):
            if counts[k]:
                new_cents[k] /= counts[k]
            else:
                new_cents[k] = rng.uniform(Xc.min(0), Xc.max(0))
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    mu = X_tr.mean(0)
    sd = X_tr.std(0)
    sd[sd == 0] = 1.0
    Z_tr = (X_tr - mu) / sd
    Z_tune = (X_tune - mu) / sd

    best_K, best_acc = 1, -1.0
    for K in range(1, MAX_K + 1):
        prototypes = []
        proto_class = []
        for c in range(C):
            cents = kmeans_class(Z_tr[y_tr == c], K, rng)
            prototypes.append(cents)
            proto_class.extend([c] * len(cents))
        prototypes = np.vstack(prototypes)
        proto_class = np.array(proto_class, np.uint8)
        dists = ((Z_tune[:, None, :] - prototypes[None, :, :]) ** 2).sum(2)
        pred = proto_class[dists.argmin(1)]
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    mu_all = X.mean(0)
    sd_all = X.std(0)
    sd_all[sd_all == 0] = 1.0
    Z_all = (X - mu_all) / sd_all
    prototypes = []
    proto_class = []
    for c in range(C):
        cents = kmeans_class(Z_all[y == c], best_K, rng)
        prototypes.append(cents)
        proto_class.extend([c] * len(cents))
    prototypes = np.vstack(prototypes).astype(np.float32)
    proto_class = np.array(proto_class, np.uint8)
    P = prototypes.shape[0]

    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, C, P)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += proto_class.tobytes()
    out += prototypes.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d != 64 || C != 10 || P <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 2L * d * 4 + P * 1 + (long)P * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const unsigned char *proto_class = (const unsigned char *)(sd + d);
    const float *proto = (const float *)(proto_class + P);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *dists = malloc(P * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        for (int p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - pr[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        int best = 0;
        for (int p = 1; p < P; p++) if (dists[p] < dists[best]) best = p;
        unsigned char pred = proto_class[best];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```