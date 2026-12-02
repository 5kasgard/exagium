```hypothesis
Family: label-proto (prototype classifier). Learns 3 prototypes per digit class via deterministic k-means on z-scored pixels (30 prototypes total). Captures non-linear stroke variations better than linear; much faster than k-NN (30 vs 2867 references). Fails if 3 prototypes per class cannot cover within-class diversity (e.g., very different writing styles for same digit).
```
```python
"""Prototype classifier for fixed-size byte items: python3 -s -P train.py card.json train.in train.key weights.bin
Per-pixel z-scoring, then k-means (k=3) per class with fixed seed. Exports prototypes as float32."""
import json, struct, sys

import numpy as np

SEED = 1
K_PER_CLASS = 3
MAX_ITER = 50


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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-pixel z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    prototypes = []
    proto_class = []
    for c in range(C):
        Zc = Z[y == c]
        if len(Zc) == 0:
            # fallback: zero prototype
            for _ in range(K_PER_CLASS):
                prototypes.append(np.zeros(d, np.float32))
                proto_class.append(c)
            continue
        # Deterministic initialization: shuffle with fixed seed, pick first K
        idx = rng.permutation(len(Zc))[:K_PER_CLASS]
        cents = Zc[idx].copy()
        for _ in range(MAX_ITER):
            # Assign
            dists = ((Zc[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
            assign = dists.argmin(axis=1)
            # Update
            new_cents = np.zeros_like(cents)
            counts = np.zeros(K_PER_CLASS, np.int32)
            for i, a in enumerate(assign):
                new_cents[a] += Zc[i]
                counts[a] += 1
            for k in range(K_PER_CLASS):
                if counts[k] > 0:
                    new_cents[k] /= counts[k]
                else:
                    # Re-initialize empty cluster to a random point
                    new_cents[k] = Zc[rng.integers(len(Zc))]
            if np.allclose(cents, new_cents):
                cents = new_cents
                break
            cents = new_cents
        for k in range(K_PER_CLASS):
            prototypes.append(cents[k])
            proto_class.append(c)

    P = np.stack(prototypes).astype(np.float32)  # (C*K, d)
    pc = np.array(proto_class, dtype=np.uint8)

    # Pack: magic, d, K, C, mean[d], sd[d], P[C*K][d], pc[C*K]
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, K_PER_CLASS, C)
    out += mu.tobytes() + sd.tobytes()
    out += P.tobytes()
    out += pc.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Prototype classifier: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class of nearest prototype (L2 on z-scored). */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 3 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int P = C * K;  // 30
    long expected = 16L + (long)d * 4 * 2 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *proto = (const float *)(sd + d);
    const unsigned char *pclass = (const unsigned char *)(proto + (long)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) znorm[j] = (xi[j] - mu[j]) / sd[j];
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            const float *pr = proto + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = znorm[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_class = pclass[p]; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```