```hypothesis
Family: label-diff (linear model on raw + first/second differences).
Why: Anomalies are local temporal disruptions (spikes, level shifts, freq changes) that produce large derivatives; differences suppress the smooth sinusoidal baseline and amplify anomalies. A linear model on [x, Δx, Δ²x] (192 features) captures this with ~800 FLOPs/item.
Failure: Dev accuracy ≤ label-linear baseline, or CPU cost > 2× label-linear without accuracy gain.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    X = X_bytes.astype(np.float32)
    d1 = np.zeros_like(X)
    d1[:, 1:] = X[:, 1:] - X[:, :-1]
    d2 = np.zeros_like(X)
    d2[:, 2:] = d1[:, 2:] - d1[:, 1:-1]
    feat = np.concatenate([X, d1, d2], axis=1)

    mean = feat.mean(axis=0)
    std = feat.std(axis=0)
    std[std == 0] = 1.0
    Z = (feat - mean) / std

    rng = np.random.default_rng(SEED)
    k = Z.shape[1]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    inv_std = 1.0 / (std + 1e-8)
    magic = 0x46464944  # "DIFF" little-endian
    nfeat = 192
    out = struct.pack("<3I", magic, nfeat, C)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x46464944) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 192 || nclass != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * nfeat * 4 + 4L * nclass;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mean = (float *)(wbuf + 12);
    float *inv_std = mean + nfeat;
    float *W = inv_std + nfeat;
    float *b = (float *)(W + nfeat * nclass);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[192];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) feat[j] = xi[j];
        feat[64] = 0.0f;
        for (int j = 1; j < 64; j++) feat[64 + j] = xi[j] - xi[j-1];
        feat[128] = feat[129] = 0.0f;
        for (int j = 2; j < 64; j++) feat[128 + j] = feat[64 + j] - feat[64 + j - 1];

        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 192; f++) {
            float z = (feat[f] - mean[f]) * inv_std[f];
            score[0] += z * W[f * 2 + 0];
            score[1] += z * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```