```hypothesis
Family: label-lvq (Learning Vector Quantization with 3 prototypes/class).
Why: LVQ learns a small set of prototypes (30×64 floats ≈ 7.5 KiB) that capture non-linear class boundaries; inference is a tight loop of 30×64 FMAs on L1-resident data, so it should beat label-linear's 0.9613 accuracy at lower Ir/item.
Failure: dev accuracy ≤ 0.9613 or Ir/item ≥ 5058.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
N_PROTO_PER_CLASS = 3
LR_START, LR_END = 0.1, 0.001
EPOCHS = 20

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
    n, d = X.shape
    C = card["classes"]

    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    Xn_shuf = Xn[order]
    y_shuf = y[order]

    prototypes = []
    proto_labels = []
    for c in range(C):
        class_mask = (y_shuf == c)
        class_samples = Xn_shuf[class_mask]
        k = min(N_PROTO_PER_CLASS, len(class_samples))
        for i in range(k):
            prototypes.append(class_samples[i].copy())
            proto_labels.append(c)
        while len([l for l in proto_labels if l == c]) < N_PROTO_PER_CLASS:
            prototypes.append(class_samples[0] + rng.normal(0, 0.01, d).astype(np.float32))
            proto_labels.append(c)

    prototypes = np.array(prototypes, dtype=np.float32)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    n_proto = len(prototypes)

    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / (EPOCHS - 1)) if EPOCHS > 1 else LR_START
        order = rng.permutation(n)
        for idx in order:
            x = Xn[idx]
            dists = np.sum((prototypes - x) ** 2, axis=1)
            best = np.argmin(dists)
            if proto_labels[best] == y[idx]:
                prototypes[best] += lr * (x - prototypes[best])
            else:
                prototypes[best] -= lr * (x - prototypes[best])

    magic = 0x4C565131
    labels_padded = np.zeros((n_proto + 3) // 4 * 4, dtype=np.uint8)
    labels_padded[:n_proto] = proto_labels

    out = struct.pack("<4i", magic, n_proto, d, C)
    out += prototypes.astype("<f4").tobytes()
    out += labels_padded.tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()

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
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int n_proto = hd[1], d = hd[2], C = hd[3];
    if (n_proto <= 0 || d != 64 || C != 10) { fprintf(stderr, "bad weights: dims\n"); return 3; }

    int labels_padded = (n_proto + 3) & ~3;
    long expected = 16L + (long)n_proto * d * 4 + labels_padded + (long)d * 4 * 2;
    if (nw != expected) { fprintf(stderr, "bad weights: size %ld != %ld\n", nw, expected); return 3; }

    float *prototypes = (float *)(wb + 16);
    unsigned char *proto_labels = wb + 16 + (long)n_proto * d * 4;
    float *mean = (float *)(wb + 16 + (long)n_proto * d * 4 + labels_padded);
    float *std = mean + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *dists = malloc(n_proto * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int p = 0; p < n_proto; p++) {
            float sum = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - proto[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        int best = 0;
        for (int p = 1; p < n_proto; p++) {
            if (dists[p] < dists[best]) best = p;
        }
        unsigned char label = proto_labels[best];
        put_rec(stdout, &label, 1);
    }
    return 0;
}
```