```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise interactions (marital-status×relationship, education×occupation, capital-gain×hours-per-week) that linear models miss. FM captures all pairwise interactions via factorized embeddings (K=8) with O(d*K) inference cost, cheaper than MLP. If dev accuracy ≤ label-linear (0.8524), the interaction signal is too weak or K=8 is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 300000, 50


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

    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, 256, C)) * 0.01).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K)) * 0.01).astype(np.float32)

    params = [w0, w, v]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            linear = w0 + np.sum(w[np.arange(d)[:, None], xb.T, :], axis=0)
            v_sel = v[np.arange(d)[:, None], xb.T].transpose(1, 0, 2)
            v_sum = v_sel.sum(axis=1)
            sum_sq = np.sum(v_sum ** 2, axis=1)
            sq_sum = np.sum(v_sel ** 2, axis=(1, 2))
            interaction = 0.5 * (sum_sq - sq_sum)
            logits = linear + interaction[:, None]

            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            g = probs / B

            g_total = g.sum(axis=1)

            gw0 = g.sum(axis=0)
            gw = np.zeros_like(w)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(gw[j, :, c], vals, g[:, c])

            gv = np.zeros_like(v)
            for j in range(d):
                vals = xb[:, j]
                for f in range(K):
                    coeff = g_total * (v_sum[:, f] - v[j, vals, f])
                    np.add.at(gv[j, :, f], vals, coeff)

            gw0 += L2 * w0
            gw += L2 * w
            gv += L2 * v
            grads = [gw0, gw, gv]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_adam = state[i]
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *v = w + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *linear = malloc(sizeof(float) * C);
    float *v_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) linear[c] = w0[c];
        for (int j = 0; j < d; j++) {
            const float *wj = w + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) linear[c] += wj[c];
        }

        for (int f = 0; f < K; f++) v_sum[f] = 0.0f;
        float sq_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *vj = v + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = vj[f];
                v_sum[f] += val;
                sq_sum += val * val;
            }
        }
        float sum_sq = 0.0f;
        for (int f = 0; f < K; f++) sum_sq += v_sum[f] * v_sum[f];
        float interaction = 0.5f * (sum_sq - sq_sum);

        unsigned char best = 0;
        float best_score = linear[0] + interaction;
        for (int c = 1; c < C; c++) {
            float score = linear[c] + interaction;
            if (score > best_score) {
                best_score = score;
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```