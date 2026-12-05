```hypothesis
Family: label-lvq (Learning Vector Quantization with 3 prototypes/class).
Why: Optdigits has non-linear class boundaries in pixel space; LVQ learns prototypes that adapt to local structure while keeping inference at ~30*64=1920 FLOPs/item (vs linear's 64*10=640). Beats linear if boundaries are non-linear; fails if linear suffices or prototypes overfit.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
EPOCHS = 20
LR_START = 0.1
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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Initialize prototypes: 3 per class, randomly sampled from class data
    protos = []
    proto_classes = []
    for c in range(C):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=PROTOS_PER_CLASS, replace=False)
        protos.append(X[chosen].astype(np.float32))
        proto_classes.extend([c] * PROTOS_PER_CLASS)
    protos = np.vstack(protos)  # (C*P, d)
    proto_classes = np.array(proto_classes, dtype=np.int32)

    # LVQ1 training
    n = X.shape[0]
    Xf = X.astype(np.float32)
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for idx in order:
            x = Xf[idx]
            true_y = y[idx]
            diff = protos - x
            dist2 = np.sum(diff * diff, axis=1)
            nearest = np.argmin(dist2)
            if proto_classes[nearest] == true_y:
                protos[nearest] += lr * (x - protos[nearest])
            else:
                protos[nearest] -= lr * (x - protos[nearest])

    # Save weights
    magic = 0x4C565131  # "LVQ1"
    P = PROTOS_PER_CLASS
    out = struct.pack("<4i", magic, d, P, C)
    out += protos.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (C < 1 || C > 256 || P < 1 || nw != 16 + 4L * (long)C * P * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    int M = C * P;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * M);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            float sum = 0.0f;
            const float *pm = protos + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - pm[j];
                sum += diff * diff;
            }
            dist[m] = sum;
        }
        int best_m = 0;
        for (int m = 1; m < M; m++) {
            if (dist[m] < dist[best_m]) best_m = m;
        }
        unsigned char best_class = (unsigned char)(best_m / P);
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```