```hypothesis
Family: label-adjquad (Linear classifier with adjacent-pixel quadratic features).
Why: Optdigits 8x8 digits have strong local spatial correlations (strokes, curves) that a purely linear per-pixel model misses. Adding 112 products of horizontally/vertically adjacent normalized pixels captures these at minimal cost (176 features vs 64). The model stays a convex logistic regression, trains fast/deterministically, and inference adds only ~112 multiplications over the linear baseline.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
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


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd

    pairs = []
    for r in range(8):
        for c in range(7):
            pairs.append((r * 8 + c, r * 8 + c + 1))
    for r in range(7):
        for c in range(8):
            pairs.append((r * 8 + c, (r + 1) * 8 + c))
    pairs = np.array(pairs, dtype=np.int32)

    Q = Z[:, pairs[:, 0]] * Z[:, pairs[:, 1]]
    mu_q = Q.mean(axis=0)
    sd_q = Q.std(axis=0)
    sd_q[sd_q == 0] = 1.0
    Q_norm = (Q - mu_q) / sd_q

    F = np.concatenate([Z, Q_norm], axis=1).astype(np.float32)
    nfeat = F.shape[1]

    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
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
            f, yy = F[idx], y[idx]
            scores = f @ W + b
            g = sg(scores, yy)
            grad_W = f.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    MAGIC = 0x41444A51
    header = struct.pack("<4i", MAGIC, d, C, nfeat)
    out = header
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += mu_q.astype("<f4").tobytes()
    out += sd_q.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41444A51) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], nfeat = hd[3];
    if (d != 64 || C != 10 || nfeat != 176) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (64+64+112+112)*4 + 176*10*4 + 10*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mu = ptr; ptr += 64;
    const float *sd = ptr; ptr += 64;
    const float *mu_q = ptr; ptr += 112;
    const float *sd_q = ptr; ptr += 112;
    const float *W = ptr; ptr += 176 * 10;
    const float *b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(64 * sizeof(float));
    float *q = malloc(112 * sizeof(float));
    float *scores = malloc(10 * sizeof(float));

    int pairs[112][2];
    int pidx = 0;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 7; c++) {
            pairs[pidx][0] = r*8 + c;
            pairs[pidx][1] = r*8 + c + 1;
            pidx++;
        }
    }
    for (int r = 0; r < 7; r++) {
        for (int c = 0; c < 8; c++) {
            pairs[pidx][0] = r*8 + c;
            pairs[pidx][1] = (r+1)*8 + c;
            pidx++;
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < 64; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        for (int p = 0; p < 112; p++) {
            float prod = z[pairs[p][0]] * z[pairs[p][1]];
            q[p] = (prod - mu_q[p]) / sd_q[p];
        }

        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
        }
        for (int f = 0; f < 64; f++) {
            float zf = z[f];
            for (int c = 0; c < C; c++) {
                scores[c] += zf * W[f * C + c];
            }
        }
        for (int f = 0; f < 112; f++) {
            float qf = q[f];
            for (int c = 0; c < C; c++) {
                scores[c] += qf * W[(64 + f) * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```