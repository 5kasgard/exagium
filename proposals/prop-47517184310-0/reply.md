```hypothesis
Prototype classifier (LVQ) with 2–4 prototypes/class, tuned on the last 20% of train. 
Beats linear (96.1%) by learning non-linear boundaries with 20–40 prototypes vs 2867 train items. 
Inference cost ~2k–4k multiply-adds (between linear and mlp16). 
Fails if LVQ converges poorly or prototypes overfit the small dataset.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
LR = 0.1
EPOCHS = 50
P_CANDIDATES = [2, 3, 4]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_proto(X, y, C, d, P, rng, lr=LR, epochs=EPOCHS):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    total = C * P
    proto = np.zeros((total, d), dtype=np.float32)
    proto_sq = np.zeros(total, dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.sum() == 0:
            continue
        mean = Xf[mask].mean(axis=0)
        for p in range(P):
            idx = c * P + p
            noise = rng.normal(0, 0.1, d).astype(np.float32)
            proto[idx] = mean + noise
            proto_sq[idx] = np.sum(proto[idx] ** 2)
    curr_lr = lr
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            x_sq = np.sum(x ** 2)
            dots = np.dot(proto, x)
            dists = x_sq - 2 * dots + proto_sq
            nearest = np.argmin(dists)
            proto_class = nearest // P
            diff = x - proto[nearest]
            if proto_class == y[i]:
                proto[nearest] += curr_lr * diff
            else:
                proto[nearest] -= curr_lr * diff
            proto_sq[nearest] = np.sum(proto[nearest] ** 2)
        curr_lr *= 0.99
    return proto, proto_sq

def eval_proto(X, y, proto, proto_sq, C, P):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    correct = 0
    for i in range(n):
        x = Xf[i]
        x_sq = np.sum(x ** 2)
        dots = np.dot(proto, x)
        dists = x_sq - 2 * dots + proto_sq
        nearest = np.argmin(dists)
        if (nearest // P) == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_all.shape[0]
    n_train = int(0.8 * n)
    X_train, X_tune = X_all[:n_train], X_all[n_train:]
    y_train, y_tune = y_all[:n_train], y_all[n_train:]
    rng = np.random.default_rng(SEED)
    best_P, best_acc = P_CANDIDATES[0], -1.0
    for P in P_CANDIDATES:
        proto, proto_sq = train_proto(X_train, y_train, C, d, P, rng)
        acc = eval_proto(X_tune, y_tune, proto, proto_sq, C, P)
        if acc > best_acc:
            best_acc, best_P = acc, P
    rng_final = np.random.default_rng(SEED)
    proto, proto_sq = train_proto(X_all, y_all, C, d, best_P, rng_final)
    magic = 0x544F5250
    total = C * best_P
    out = struct.pack("<4i", magic, d, C, best_P)
    out += proto.astype("<f4").tobytes()
    out += proto_sq.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    int total = C * P;
    long expected = 16L + 4L * (total * (d + 1));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *proto = (const float *)(hd + 4);
    const float *proto_sq = proto + (long)total * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(d * sizeof(float));
    if (!x_f) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float x_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            x_f[j] = v;
            x_sq += v * v;
        }
        float best_dist = 1e30f;
        int best_proto = 0;
        for (int p = 0; p < total; p++) {
            const float *w = proto + (long)p * d;
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += w[j] * x_f[j];
            float dist = x_sq - 2.0f * dot + proto_sq[p];
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        unsigned char best_class = best_proto / P;
        put_rec(stdout, &best_class, 1);
    }
    free(x_f);
    return 0;
}
```