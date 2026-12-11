```hypothesis
Family: label-lvq (Learning Vector Quantization). Prototype-based classifier with 1-5 learned prototypes per class. Well-suited for optdigits: low-dimensional (64D), small dataset, ordinal features on same scale (0-16). LVQ learns decision boundaries by moving prototypes toward same-class samples and away from others. Expected to beat label-linear (0.9613) by capturing non-linear class structure with multiple prototypes per class, at lower inference cost than label-mlp16 (fewer FLOPs: ~n_protos*d vs MLP's d*H + H*C). Failure would show if tuning accuracy doesn't exceed 0.965 or if prototype collapse occurs.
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

def lvq_train(X, y, n_protos_per_class, lr, epochs, rng):
    n, d = X.shape
    C = int(y.max()) + 1
    prototypes = []
    proto_labels = []
    for c in range(C):
        class_mask = (y == c)
        class_X = X[class_mask]
        if len(class_X) == 0:
            continue
        idx = rng.choice(len(class_X), size=n_protos_per_class, replace=len(class_X) < n_protos_per_class)
        for i in idx:
            prototypes.append(class_X[i].astype(np.float32))
            proto_labels.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    n_protos = len(prototypes)
    for epoch in range(epochs):
        curr_lr = lr * (1.0 - epoch / epochs)
        order = rng.permutation(n)
        for idx in order:
            x = X[idx].astype(np.float32)
            y_true = y[idx]
            dists = np.sum((prototypes - x) ** 2, axis=1)
            nearest = np.argmin(dists)
            if proto_labels[nearest] == y_true:
                prototypes[nearest] += curr_lr * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= curr_lr * (x - prototypes[nearest])
    return prototypes, proto_labels

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    best_acc = -1.0
    best_params = None
    best_protos = None
    best_labels = None
    for n_protos_per_class in [1, 2, 3, 4, 5]:
        for lr in [0.1, 0.05, 0.01]:
            for epochs in [10, 20, 30, 50]:
                protos, p_labels = lvq_train(X_train, y_train, n_protos_per_class, lr, epochs, np.random.default_rng(1))
                diffs = X_tune[:, np.newaxis, :].astype(np.float32) - protos[np.newaxis, :, :]
                dists = np.sum(diffs ** 2, axis=2)
                nearest = np.argmin(dists, axis=1)
                preds = p_labels[nearest]
                acc = np.mean(preds == y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_protos_per_class, lr, epochs)
                    best_protos = protos.copy()
                    best_labels = p_labels.copy()
    print(f"Best tuning acc: {best_acc:.4f} params: {best_params}", file=sys.stderr)
    protos, p_labels = lvq_train(X, y, *best_params, np.random.default_rng(1))
    n_protos = len(protos)
    magic = 0x4C565131
    out = struct.pack("<4I", magic, n_protos, d, C)
    out += protos.astype("<f4").tobytes()
    out += p_labels.astype("<u1").tobytes()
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t n_protos = hd[1], d = hd[2], C = hd[3];
    if (d != 64 || C != 10 || n_protos == 0 || n_protos > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 16 + n_protos * d * sizeof(float) + n_protos * sizeof(unsigned char);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)(protos + n_protos * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(d * sizeof(float));
    float *dists = malloc(n_protos * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        for (uint32_t j = 0; j < d; j++) input_f[j] = (float)xi[j];
        for (uint32_t p = 0; p < n_protos; p++) {
            float sum = 0.0f;
            const float *proto = protos + p * d;
            for (uint32_t j = 0; j < d; j++) {
                float diff = input_f[j] - proto[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        uint32_t best_p = 0;
        for (uint32_t p = 1; p < n_protos; p++)
            if (dists[p] < dists[best_p]) best_p = p;
        unsigned char pred = proto_labels[best_p];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```