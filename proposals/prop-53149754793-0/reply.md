```hypothesis
Family: label-diff-linear. A linear classifier on 189 features (64 raw bytes, 63 first differences, 62 second differences), each standardized per feature on training data. Anomalies (spikes, level shifts, frequency changes) manifest strongly in difference features, which a plain per-byte linear model misses. If dev accuracy does not exceed label-linear by >0.5%, the hypothesis fails.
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
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    X_i = X.astype(np.int16)
    f0 = X_i.astype(np.float32)  # 64
    f1 = (X_i[:, 1:] - X_i[:, :-1]).astype(np.float32)  # 63
    f2 = (X_i[:, 2:] - 2*X_i[:, 1:-1] + X_i[:, :-2]).astype(np.float32)  # 62
    return np.concatenate([f0, f1, f2], axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = X_bytes.shape[0]

    Z = compute_features(X_bytes)  # (n, F)
    F = Z.shape[1]

    mean = Z.mean(axis=0).astype(np.float32)
    std = Z.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = (1.0 / std).astype(np.float32)
    Z = (Z - mean) * inv_std

    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = Y[idx]
            logits = z @ W + b
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = probs - yy
            grad_W = (z.T @ grad) / len(idx) + L2 * W
            grad_b = grad.sum(axis=0) / len(idx)
            grads = [grad_W, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x4449464C  # "DIFL"
    header = struct.pack("<4i", magic, F, C, 0)
    data_bytes = header
    data_bytes += mean.astype("<f4").tobytes()
    data_bytes += inv_std.astype("<f4").tobytes()
    data_bytes += W.astype("<f4").tobytes()
    data_bytes += b.astype("<f4").tobytes()
    open(weights_out, "wb").write(data_bytes)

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 189) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L*F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(wbuf + 16);
    float *inv_std = mean + F;
    float *weights = inv_std + F;
    float *bias = weights + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) {
            float val = xi[j];
            feat[j] = (val - mean[j]) * inv_std[j];
        }
        for (int j = 0; j < 63; j++) {
            float diff = (float)xi[j+1] - (float)xi[j];
            feat[64 + j] = (diff - mean[64 + j]) * inv_std[64 + j];
        }
        for (int j = 0; j < 62; j++) {
            float diff2 = (float)xi[j+2] - 2.0f*(float)xi[j+1] + (float)xi[j];
            feat[64 + 63 + j] = (diff2 - mean[64 + 63 + j]) * inv_std[64 + 63 + j];
        }

        score[0] = bias[0];
        score[1] = bias[1];
        for (int f = 0; f < F; f++) {
            float w0 = weights[(long)f * C + 0];
            float w1 = weights[(long)f * C + 1];
            score[0] += feat[f] * w0;
            score[1] += feat[f] * w1;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```