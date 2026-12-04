```hypothesis
Factorization machines (FM) model pairwise feature interactions via low-rank embeddings, capturing combinatorial effects (e.g., education×occupation) that are known to be predictive in the Adult dataset. With k=8 factors the model adds only ~224 multiply-adds per item (14 columns × 2 classes × 8 factors) – far less than label-mlp16 – while providing explicit interaction terms that a linear model lacks. If dev accuracy does not exceed label-linear's 0.8524, the FM's factorization is insufficient or the interactions are not learnable with this optimization.
```
```python
import json, math, struct, sys

import numpy as np

K = 8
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
    d_orig = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = []
    d_exp = 0
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
        d_exp += E.shape[1]

    w0 = np.zeros(C, np.float32)
    w = (rng.uniform(-1, 1, (C, d_exp)) * math.sqrt(6.0 / d_exp)).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, d_exp, K)) * math.sqrt(6.0 / (d_exp + K))).astype(np.float32)
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    Z_list = []
    for j, E in enumerate(enc):
        Z_list.append(E[X[:, j]])
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    Z_sq = Z * Z

    n = Z.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            z_sq = Z_sq[idx]
            yy = y[idx]

            scores = np.zeros((len(yy), C), np.float32)
            S = np.zeros((C, len(yy), K), np.float32)
            for c in range(C):
                scores[:, c] = w0[c] + z @ w[c]
                S[c] = z @ V[c]
                interaction = 0.5 * np.sum(S[c]**2 - z_sq @ (V[c]**2), axis=1)
                scores[:, c] += interaction

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            dscores = probs
            dscores[np.arange(len(yy)), yy] -= 1.0
            dscores /= len(yy)

            grad_w0 = np.zeros(C, np.float32)
            grad_w = np.zeros((C, d_exp), np.float32)
            grad_V = np.zeros((C, d_exp, K), np.float32)

            for c in range(C):
                dc = dscores[:, c]
                grad_w0[c] = dc.sum()
                grad_w[c] = z.T @ dc + L2 * w[c]
                for f in range(K):
                    Sf = S[c, :, f]
                    Vf = V[c, :, f]
                    term = dc[:, None] * (Sf[:, None] - Vf * z)
                    grad_V[c, :, f] = z.T @ term + L2 * Vf

            grads = [grad_w0, grad_w, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    linear_contrib = np.zeros((d_orig, 256, C), np.float32)
    embed_contrib = np.zeros((d_orig, 256, C, K), np.float32)

    offset = 0
    for j, E in enumerate(enc):
        d_j = E.shape[1]
        for c in range(C):
            linear_contrib[j, :, c] = E @ w[c, offset:offset + d_j]
            for f in range(K):
                embed_contrib[j, :, c, f] = E @ V[c, offset:offset + d_j, f]
        offset += d_j

    magic = 0x464D3132
    out = struct.pack("<4i", magic, d_orig, K, C)
    out += w0.astype("<f4").tobytes()
    out += linear_contrib.astype("<f4").tobytes()
    out += embed_contrib.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16;
    expected += 4L * C;
    expected += 4L * d * 256 * C;
    expected += 4L * d * 256 * C * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *w0 = ptr; ptr += C;
    const float *linear_contrib = ptr; ptr += (long)d * 256 * C;
    const float *embed_contrib = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];
    float S[2][32];
    float sum_sq[2][32];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            for (int f = 0; f < K; f++) {
                S[c][f] = 0.0f;
                sum_sq[c][f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += linear_contrib[((long)j * 256 + v) * C + c];
                for (int f = 0; f < K; f++) {
                    float ec = embed_contrib[(((long)j * 256 + v) * C + c) * K + f];
                    S[c][f] += ec;
                    sum_sq[c][f] += ec * ec;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float interaction = 0.0f;
            for (int f = 0; f < K; f++) {
                interaction += S[c][f] * S[c][f] - sum_sq[c][f];
            }
            scores[c] += 0.5f * interaction;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```