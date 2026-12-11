```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which is highly effective for tabular data with mixed ordinal/categorical features like Adult. They add only O(d*K) inference cost (d=14, K=8 → ~200 FLOPs/item) vs label-linear's O(d), while capturing interactions that linear models miss. If dev accuracy ≤ 0.8524 (label-linear), the interaction structure isn't beneficial here or K=8 is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 50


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def compute_logits(Xb):
        bs = Xb.shape[0]
        logits = np.zeros((bs, C), np.float32)
        for c in range(C):
            logits[:, c] = w0[c]
            for j in range(d):
                logits[:, c] += w[c, j, Xb[:, j]]
            sum_V = np.zeros((bs, K), np.float32)
            sum_V_sq = np.zeros((bs, K), np.float32)
            for j in range(d):
                vj = V[c, j, Xb[:, j]]
                sum_V += vj
                sum_V_sq += vj * vj
            logits[:, c] += 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
        return logits

    def sgd_step(Xb, yb):
        bs = Xb.shape[0]
        logits = compute_logits(Xb)
        lmax = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - lmax)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        grad_logits = probs
        grad_logits[np.arange(bs), yb] -= 1.0
        grad_logits /= bs

        gw0 = np.zeros(C, np.float32)
        gw = np.zeros((C, d, 256), np.float32)
        gV = np.zeros((C, d, 256, K), np.float32)

        for c in range(C):
            g = grad_logits[:, c]
            gw0[c] = np.sum(g)
            for j in range(d):
                np.add.at(gw[c, j], Xb[:, j], g)
            sum_V = np.zeros((bs, K), np.float32)
            for j in range(d):
                sum_V += V[c, j, Xb[:, j]]
            for j in range(d):
                vj = V[c, j, Xb[:, j]]
                g_exp = g[:, np.newaxis]
                gV_j = g_exp * (sum_V - vj)
                for f in range(K):
                    np.add.at(gV[c, j, :, f], Xb[:, j], gV_j[:, f])
        gw += L2 * w
        gV += L2 * V
        return [gw0, gw, gV]

    t = 0
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            grads = sgd_step(X[idx], y[idx])
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * C + 4L * C * d * 256 + 4L * C * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *V = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V_sq = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = w0[c];
            for (int j = 0; j < d; j++)
                logits[c] += w[(long)c * d * 256 + j * 256 + xi[j]];
            memset(sum_V, 0, sizeof(float) * K);
            memset(sum_V_sq, 0, sizeof(float) * K);
            for (int j = 0; j < d; j++) {
                const float *vj = V + ((long)c * d * 256 + j * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float val = vj[f];
                    sum_V[f] += val;
                    sum_V_sq[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) inter += sum_V[f] * sum_V[f] - sum_V_sq[f];
            logits[c] += 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```