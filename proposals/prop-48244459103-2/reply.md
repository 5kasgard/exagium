```hypothesis
Family: label-fm (Factorization Machine). Adult has strong pairwise interactions (education×occupation, marital×sex) that linear models miss. A rank-4 FM adds only ~140 float ops/item (vs 719 Ir/item for label-linear) by learning per-(column,value,class) latent vectors and computing 0.5*(Σv)²-Σv² per class. Expect dev accuracy >0.8524; if ≤0.8524, interactions aren't captured or k=4 is too small.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W_lin, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            scores = np.zeros((B, C), np.float32)
            sum_lat = np.zeros((B, C, K), np.float32)
            sum_lat_sq = np.zeros((B, C, K), np.float32)

            scores += b
            for j in range(d):
                v = xb[:, j]
                scores += W_lin[j, v]
                V_jv = V[j, v]
                sum_lat += V_jv
                sum_lat_sq += V_jv * V_jv

            fm = 0.5 * ((sum_lat**2 - sum_lat_sq).sum(axis=2))
            scores += fm

            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            g = probs / B

            db = g.sum(axis=0)
            dW_lin = np.zeros_like(W_lin)
            dV = np.zeros_like(V)

            for j in range(d):
                v = xb[:, j]
                for c in range(C):
                    np.add.at(dW_lin[j, :, c], v, g[:, c])
                V_jv = V[j, v]
                diff = sum_lat - V_jv
                for c in range(C):
                    for f in range(K):
                        np.add.at(dV[j, :, c, f], v, g[:, c] * diff[:, c, f])

            dW_lin += L2 * W_lin
            dV += L2 * V

            grads = [dW_lin, dV, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad params\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)d * 256 * C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T_lin = (const float *)(hd + 4);
    const float *b1 = T_lin + (long)d * 256 * C;
    const float *V = b1 + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_lat = malloc(sizeof(float) * C * K);
    float *sum_lat_sq = malloc(sizeof(float) * C * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            score[c] = b1[c];
            for (int f = 0; f < K; f++) {
                sum_lat[c*K + f] = 0.0f;
                sum_lat_sq[c*K + f] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            long base = ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) {
                score[c] += T_lin[base + c];
                long vbase = (base + c) * K;
                for (int f = 0; f < K; f++) {
                    float val = V[vbase + f];
                    sum_lat[c*K + f] += val;
                    sum_lat_sq[c*K + f] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float sl = sum_lat[c*K + f];
                fm += sl * sl - sum_lat_sq[c*K + f];
            }
            score[c] += 0.5f * fm;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```