```hypothesis
Family: label-proto (nearest prototype classifier). Each class is represented by P=3 prototypes learned via k-means on z-scored features; inference computes squared Euclidean distance to all 30 prototypes and picks the class of the nearest. Optdigits classes form tight clusters in pixel space, so a small set of prototypes captures non-linear boundaries better than a linear model. With 30×64=1920 distance ops/item it should stay well below label-linear's 5059 Ir/item. Failure: dev accuracy ≤ 0.9613 (linear) or Ir/item > 6000.
```
```python
"""label-proto: nearest prototype classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns P prototypes per class via k-means on
z-scored training features. Exports: magic, d, C, P, mean[d], inv_std[d], protos[C*P][d], proto_class[C*P]."""
import json, struct, sys
import numpy as np

SEED = 1
P = 3          # prototypes per class
MAX_ITER = 100
TOL = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    """X: (n, d), returns centroids (k, d). k-means++ init + Lloyd."""
    n, d = X.shape
    cents = np.empty((k, d), np.float32)
    # k-means++
    cents[0] = X[rng.integers(n)]
    for i in range(1, k):
        dist2 = ((X[:, None, :] - cents[:i][None, :, :]) ** 2).sum(axis=2).min(axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)]
    # Lloyd
    for _ in range(MAX_ITER):
        dist2 = ((X[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        assign = dist2.argmin(axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for j in range(n):
            c = assign[j]
            new_cents[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c]:
                new_cents[c] /= counts[c]
            else:
                new_cents[c] = X[rng.integers(n)]
        if np.max((new_cents - cents) ** 2) < TOL:
            cents = new_cents
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # z-score per feature on training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Xz = (X.astype(np.float32) - mu) * inv_sd

    # learn prototypes per class
    protos = []
    proto_class = []
    for c in range(C):
        Xc = Xz[y == c]
        if len(Xc) == 0:
            # fallback: use global mean
            cents = np.tile(mu, (P, 1))
        elif len(Xc) <= P:
            cents = np.repeat(Xc, max(1, P // len(Xc) + 1), axis=0)[:P]
        else:
            cents = kmeans(Xz[y == c], P, rng)
        protos.append(cents)
        proto_class.extend([c] * P)

    protos = np.vstack(protos).astype(np.float32)          # (C*P, d)
    proto_class = np.array(proto_class, dtype=np.uint8)    # (C*P,)

    # pack weights: magic, d, C, P, mean[d], inv_sd[d], protos[C*P][d], proto_class[C*P]
    magic = 0x50524F54  # "PROT"
    n_protos = C * P
    header = struct.pack("<4i", magic, d, C, P)
    body = mu.tobytes() + inv_sd.tobytes() + protos.tobytes() + proto_class.tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (nearest prototype). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d != 64 || C != 10 || P != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int n_protos = C * P;
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)n_protos * d * 4 + (size_t)n_protos;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *inv_sd = mean + d;
    const float *protos = inv_sd + d;
    const unsigned char *proto_class = (const unsigned char *)(protos + (size_t)n_protos * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) znorm[j] = (xi[j] - mean[j]) * inv_sd[j];

        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int p = 0; p < n_protos; p++) {
            const float *pr = protos + (size_t)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = znorm[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_class = proto_class[p]; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```