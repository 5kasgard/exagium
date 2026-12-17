```hypothesis
Family: label-tdiff (temporal-difference linear). Anomalies in smooth sinusoids—spikes, level shifts, frequency changes—create sharp discontinuities in 1st/2nd derivatives. A linear model on [z-scored signal, Δz, Δ²z] captures these with 192 features vs. 64, adding negligible compute. Failure mode: quantization noise swamps differences or anomalies are too subtle for local derivatives.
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    rng = np.random.default_rng(SEED)

    # per-position z-score on training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)          # (n, 64)
    Z1 = np.diff(Z, axis=1, prepend=Z[:, :1])                          # (n, 64)
    Z2 = np.diff(Z1, axis=1, prepend=Z1[:, :1])                        # (n, 64)
    Z_all = np.concatenate([Z, Z1, Z2], axis=1).astype(np.float32)     # (n, 192)
    k = Z_all.shape[1]

    # logistic regression (H=0)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export: magic, d, H, C, mu[d], sd[d], W[k*C], b[C]
    out = struct.pack("<4i", 0x54444631, d, 0, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54444631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H != 0) { fprintf(stderr, "bad weights config\n"); return 3; }
    int k = 3 * d;  // original + diff1 + diff2
    long expected = 16L + 4L * (2L * d + (long)k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W  = sd + d;
    const float *b  = W + (long)k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *z1 = malloc(sizeof(float) * d);
    float *z2 = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        // first difference (prepend 0)
        z1[0] = 0.0f;
        for (int j = 1; j < d; j++) z1[j] = z[j] - z[j - 1];
        // second difference (prepend 0)
        z2[0] = 0.0f;
        for (int j = 1; j < d; j++) z2[j] = z1[j] - z1[j - 1];

        // concatenate features
        memcpy(feat, z, d * sizeof(float));
        memcpy(feat + d, z1, d * sizeof(float));
        memcpy(feat + 2 * d, z2, d * sizeof(float));

        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < k; f++) {
            float xf = feat[f];
            if (xf == 0.0f) continue;
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += xf * wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```