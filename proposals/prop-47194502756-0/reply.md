```hypothesis
Prototype-based LVQ classifier with 3 prototypes per class (30 total). Optdigits has well-separated clusters per digit; LVQ learns compact prototypes, giving near-kNN accuracy with O(1) inference. Beats label-linear (96.1%) if prototypes capture class structure better than a global linear boundary. Fails if 30 prototypes are too few for intra-class variance (expect <95%).
```
```python
"""LVQ (Learning Vector Quantization) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns K prototypes per class via LVQ2.1.
Weights: magic 0x4C565131, d, K, C, protos[K*C][d] float32, proto_class[K*C] uint8."""
import json, struct, sys
import numpy as np

SEED = 1
K = 3          # prototypes per class
EPOCHS = 30
LR_START = 0.3
LR_END = 0.01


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize K prototypes per class by sampling from that class
    protos = []
    proto_class = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            # fallback: random
            for _ in range(K):
                protos.append(rng.uniform(0, 16, d).astype(np.float32))
                proto_class.append(c)
        else:
            chosen = rng.choice(idx, size=min(K, len(idx)), replace=False)
            for j in chosen:
                protos.append(X[j].astype(np.float32))
                proto_class.append(c)
            # if fewer than K samples, duplicate with noise
            while len([p for p, cl in zip(protos, proto_class) if cl == c]) < K:
                base = protos[[i for i, cl in enumerate(proto_class) if cl == c][0]]
                protos.append(base + rng.normal(0, 0.5, d).astype(np.float32))
                proto_class.append(c)
    protos = np.array(protos, dtype=np.float32)  # (K*C, d)
    proto_class = np.array(proto_class, dtype=np.uint8)
    n_protos = protos.shape[0]

    # LVQ2.1 training
    n = X.shape[0]
    Xf = X.astype(np.float32)
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            yi = y[i]
            # squared distances
            dists = np.sum((protos - x) ** 2, axis=1)
            # find two closest prototypes
            best_two = np.argpartition(dists, 2)[:2]
            c1, c2 = proto_class[best_two[0]], proto_class[best_two[1]]
            d1, d2 = dists[best_two[0]], dists[best_two[1]]
            # LVQ2.1 condition: one correct, one incorrect, and x near boundary
            if (c1 == yi) != (c2 == yi):
                # window condition
                if min(d1, d2) / (max(d1, d2) + 1e-8) > 0.5:  # s = (1-w)/(1+w), w=0.3 -> s~0.54
                    if c1 == yi:
                        protos[best_two[0]] += lr * (x - protos[best_two[0]])
                        protos[best_two[1]] -= lr * (x - protos[best_two[1]])
                    else:
                        protos[best_two[1]] += lr * (x - protos[best_two[1]])
                        protos[best_two[0]] -= lr * (x - protos[best_two[0]))
            # Standard LVQ1 for closest
            best = best_two[0]
            if proto_class[best] == yi:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, K, C)
    out += protos.astype("<f4").tobytes()
    out += proto_class.astype("<B").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* LVQ inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class of nearest prototype. */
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
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    int n_protos = K * C;
    long expected = 16L + (long)n_protos * d * 4 + n_protos;
    if (d <= 0 || C <= 0 || C > 256 || K <= 0 || nw != expected) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(wb + 16);
    const unsigned char *proto_class = wb + 16 + (long)n_protos * d * 4;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = (float *)malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // convert to float
        for (int j = 0; j < d; j++) buf[j] = (float)xi[j];
        // find nearest prototype
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int p = 0; p < n_protos; p++) {
            const float *pr = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = buf[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```