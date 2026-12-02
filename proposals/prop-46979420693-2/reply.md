```hypothesis
Factorization Machine (label-fm) with rank-8 pairwise interactions. Adult income depends strongly on feature interactions (e.g., education × occupation, marital-status × relationship). Linear models miss these; FM captures them efficiently via low-rank factorization. Inference uses the FM trick (O(d·k) not O(d²·k)): 14 features × 8 factors × 2 classes ≈ 224 multiply-adds per item. If dev accuracy ≤ 0.8524 (label-linear), interactions aren't helping or rank is too low.
```
```python
import json, math, struct, sys
import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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

    bias = np.zeros(C, np.float32)
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    W_fac = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)

    params = [bias, W_lin, W_fac]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            scores = np.zeros((B, C), np.float32)
            sum_v = np.zeros((B, C, K), np.float32)
            sum_v_sq = np.zeros((B, C, K), np.float32)

            for c in range(C):
                lin = bias[c]
                for j in range(d):
                    lin += W_lin[j, xb[:, j], c]
                sv = np.zeros((B, K), np.float32)
                sv_sq = np.zeros((B, K), np.float32)
                for j in range(d):
                    fac = W_fac[j, xb[:, j], c, :]
                    sv += fac
                    sv_sq += fac * fac
                sum_v[:, c, :] = sv
                sum_v_sq[:, c, :] = sv_sq
                inter = 0.5 * np.sum(sv * sv - sv_sq, axis=1)
                scores[:, c] = lin + inter

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dscores = (probs / B).astype(np.float32)

            dbias = dscores.sum(axis=0)
            dW_lin = np.zeros_like(W_lin)
            dW_fac = np.zeros_like(W_fac)

            for j in range(d):
                for c in range(C):
                    np.add.at(dW_lin[j, :, c], xb[:, j], dscores[:, c])

            for j in range(d):
                for c in range(C):
                    fac_j = W_fac[j, xb[:, j], c, :]
                    grad_factor = dscores[:, c:c+1] * (sum_v[:, c, :] - fac_j)
                    for f in range(K):
                        np.add.at(dW_fac[j, :, c, f], xb[:, j], grad_factor[:, f])

            dbias += L2 * bias
            dW_lin += L2 * W_lin
            dW_fac += L2 * W_fac

            grads = [dbias, dW_lin, dW_fac]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_fac.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*C + 4L*d*256*C + 4L*d*256*C*K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lin = bias + C;
    const float *W_fac = W_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v_sq = malloc(sizeof(float) * C * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < K; f++) {
                sum_v[c*K + f] = 0.0f;
                sum_v_sq[c*K + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += W_lin[((long)j * 256 + v) * C + c];
                const float *fac = W_fac + (((long)j * 256 + v) * C + c) * K;
                for (int f = 0; f < K; f++) {
                    float fv = fac[f];
                    sum_v[c*K + f] += fv;
                    sum_v_sq[c*K + f] += fv * fv;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[c*K + f];
                inter += sv * sv - sum_v_sq[c*K + f];
            }
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```