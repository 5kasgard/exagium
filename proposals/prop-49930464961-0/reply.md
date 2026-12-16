```hypothesis
Family: label-diffmlp — a 2-layer MLP (189→32→2 ReLU) on raw bytes plus first/second differences.
Why: Anomalies (spikes, level shifts, frequency changes) in noisy sinusoids manifest as distinct patterns in local derivatives; differences expose these non-linear temporal signatures that a per-byte linear model misses.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

H = 32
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Features: original (64) + first diff (63) + second diff (62) = 189
    Xf = X.astype(np.float32)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    Z = np.concatenate([Xf, diff1, diff2], axis=1)
    nfeat = Z.shape[1]

    # Per-feature z-score
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    # Init weights
    W1 = (rng.uniform(-1, 1, (nfeat, H)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        S = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            a1 = z @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2

            g = softmax_grad(logits, yy)

            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)

            gh = g @ W2.T
            gh *= (a1 > 0)

            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, H, C, nfeat; mean[nfeat], std[nfeat]; W1, b1, W2, b2 (all float32 LE)
    magic = 0x444D4C50  # "DMLP"
    header = struct.pack("<5i", magic, d, H, C, nfeat)
    out = header + mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()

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
    if (nw < 20 || hd[0] != 0x444D4C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], nfeat = hd[4];
    if (d != 64 || C != 2 || nfeat != 189) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20 + 8L * nfeat + 4L * ((long)nfeat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + nfeat;
    const float *W1 = std + nfeat;
    const float *b1 = W1 + (long)nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) feat[j] = (float)xi[j];
        for (int j = 0; j < d - 1; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        for (int j = 0; j < d - 2; j++) feat[127 + j] = feat[64 + j + 1] - feat[64 + j];

        for (int j = 0; j < nfeat; j++) feat[j] = (feat[j] - mean[j]) / std[j];

        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < nfeat; j++) sum += feat[j] * W1[(long)j * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feat); free(h); free(logits);
    return 0;
}
```