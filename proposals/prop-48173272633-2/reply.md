```hypothesis
Factorization Machine (label-fm) adds pairwise feature interactions via low-rank embeddings to a linear model. Adult has mixed categorical/ordinal features where interactions (e.g., education × occupation) are known to matter. The O(d·K) inference (K=8) stays fast. Expect >0.855 dev accuracy; if ≤0.855, interactions are too weak or K too small.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, L2_EMB, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    w0 = np.array([0.0], dtype=np.float32)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_w0 = v_w0 = 0.0
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    t = 0

    n = len(X)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(x)

            Vx = V[np.arange(d), x.T].transpose(1, 0, 2)  # (B, d, K)
            sum_Vx = np.sum(Vx, axis=1)                   # (B, K)
            sum_Vx_sq = np.sum(Vx * Vx, axis=1)           # (B, K)
            inter = 0.5 * np.sum(sum_Vx * sum_Vx - sum_Vx_sq, axis=1)
            lin = w0 + np.sum(W[np.arange(d), x.T], axis=0)
            logits = lin + inter

            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yy).astype(np.float32)            # (B,)

            gw0 = float(np.mean(grad))

            gW = np.zeros_like(W)
            gV = np.zeros_like(V)
            for j in range(d):
                xj = x[:, j]
                cnt = np.bincount(xj, minlength=256).astype(np.float32)
                cnt[cnt == 0] = 1.0
                gW[j] = np.bincount(xj, weights=grad, minlength=256) / cnt

                Vx_j = Vx[:, j]                           # (B, K)
                diff = sum_Vx - Vx_j                      # (B, K)
                wdiff = grad[:, np.newaxis] * diff        # (B, K)
                for k in range(K):
                    gV[j, :, k] = np.bincount(xj, weights=wdiff[:, k], minlength=256) / cnt

            gW += L2 * W
            gV += L2_EMB * V

            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9**t)) / (np.sqrt(v_w0 / (1 - 0.999**t)) + 1e-8)

            m_W = 0.9 * m_W + 0.1 * gW
            v_W = 0.999 * v_W + 0.001 * gW * gW
            W -= LR * (m_W / (1 - 0.9**t)) / (np.sqrt(v_W / (1 - 0.999**t)) + 1e-8)

            m_V = 0.9 * m_V + 0.1 * gV
            v_V = 0.999 * v_V + 0.001 * gV * gV
            V -= LR * (m_V / (1 - 0.9**t)) / (np.sqrt(v_V / (1 - 0.999**t)) + 1e-8)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *W = p; p += (long)d * 256;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * K);
    float *sumV2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int kk = 0; kk < K; kk++) { sumV[kk] = 0.0f; sumV2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += W[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = Vj[kk];
                sumV[kk] += val;
                sumV2[kk] += val * val;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sumV[kk];
            inter += 0.5f * (s * s - sumV2[kk]);
        }

        float logit = lin + inter;
        float p1 = 1.0f / (1.0f + expf(-logit));
        unsigned char best = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(sumV); free(sumV2);
    return 0;
}
```