```hypothesis
label-proto: Prototype-based classifier (LVQ) with 3 prototypes per class.
Learns representative vectors per digit via k-means initialization + LVQ refinement.
Captures non-linear boundaries better than linear; inference is just 30×64
multiply-adds per item (distance to all prototypes). Fails if dev accuracy ≤ 0.9613
or Ir/item ≥ 5058 (label-linear's cost).
```

```python
"""label-proto: Prototype-based classifier (LVQ) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x50524F54, P (protos/class), C, d; float32 protos[C*P*d]."""
import json, struct, sys
import numpy as np

SEED = 1
P = 3            # prototypes per class
LVQ_EPOCHS = 20
LR_START = 0.1
LR_END = 0.01

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_init(X, k, rng):
    """Deterministic k-means++ init, then Lloyd (max 50 iters)."""
    n, d = X.shape
    cents = np.empty((k, d), np.float32)
    cents[0] = X[rng.integers(n)].astype(np.float32)
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)].astype(np.float32)
    for _ in range(50):
        assign = np.argmin(np.sum((X[:, None] - cents) ** 2, axis=2), axis=1)
        new = np.array([X[assign == j].mean(0) if (assign == j).any() else cents[j]
                        for j in range(k)], dtype=np.float32)
        if np.allclose(new, cents):
            break
        cents = new
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Initialize prototypes per class with k-means
    protos = np.zeros((C, P, d), np.float32)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) >= P:
            protos[c] = kmeans_init(Xc, P, rng)
        else:
            protos[c, :len(Xc)] = Xc[:P].astype(np.float32)
            for i in range(len(Xc), P):
                protos[c, i] = Xc[rng.integers(len(Xc))].astype(np.float32)

    # LVQ refinement
    n = len(X)
    order = np.arange(n)
    for epoch in range(LVQ_EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, LVQ_EPOCHS - 1))
        rng.shuffle(order)
        for idx in order:
            x, yc = X[idx], y[idx]
            # Find nearest prototype overall
            dists = np.sum((protos.reshape(C*P, d) - x) ** 2, axis=1)
            j = int(np.argmin(dists))
            c_win, p_win = divmod(j, P)
            if c_win == yc:
                protos[c_win, p_win] += lr * (x - protos[c_win, p_win])
            else:
                protos[c_win, p_win] -= lr * (x - protos[c_win, p_win])

    # Write weights
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, P, C, d)
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights: magic 0x50524F54, int32 P, C, d; float32 protos[C*P*d]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int P = hd[1], C = hd[2], d = hd[3];
    if (P < 1 || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (long)C * P * d) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dists = malloc(sizeof(float) * C * P);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                const float *w = protos + ((long)c * P + p) * d;
                float sum = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = xi[j] - w[j];
                    sum += diff * diff;
                }
                dists[c * P + p] = sum;
            }
        }
        unsigned char best = 0;
        float best_dist = dists[0];
        for (int c = 1; c < C; c++) {
            for (int p = 0; p < P; p++) {
                float dist = dists[c * P + p];
                if (dist < best_dist) {
                    best_dist = dist;
                    best = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```