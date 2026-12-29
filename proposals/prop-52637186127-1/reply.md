```hypothesis
Family: label-diff-linear. Adds first-difference features to the per-position linear model to capture local spikes and trends (level shifts, frequency changes) that are invisible to position-wise weights. Remains a linear model so inference stays cheap (127 features, 2 classes, ~250 FLOPs/item). If dev accuracy does not beat label-linear, it shows anomalies are not better explained by local differences or that non-linear interactions are needed.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    # Features: raw (d) + first differences (d-1)
    raw = X_bytes.astype(np.float32)
    diff1 = (X_bytes[:, 1:].astype(np.int16) - X_bytes[:, :-1].astype(np.int16)).astype(np.float32)
    F = np.concatenate([raw, diff1], axis=1)  # (n, 2*d -1)
    n_features = F.shape[1]
    # Compute mean and std per feature
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    F_norm = (F - mean) / std
    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_features, C)) * math.sqrt(6.0 / n_features)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F_norm[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Save weights
    magic = 0x4449464C  # "DIFL"
    out = struct.pack("<3I", magic, n_features, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 12 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_features = hd[1], C = hd[2];
    if (C != 2 || n_features != 127) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 12 + 4L * (n_features * 4 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(hd + 3);
    float *std = mean + n_features;
    float *W = std + n_features;
    float *b = W + (long)n_features * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)((int)xi[j+1] - (int)xi[j]);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < n_features; j++) {
            float val = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) scores[c] += val * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```