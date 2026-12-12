```hypothesis
Factorization Machine (FM) with per-class low-rank embeddings for pairwise feature interactions.
Adult's 14 quantile-binned features (5 ordinal, 9 categorical) benefit from explicit 2-way interactions;
FM captures these with O(d·K) inference (K=4) and complements linear/tree models.
Deterministic Adam on full training set (tuned on last 20%).
Fails if dev accuracy ≤ 0.8524 (label-linear) or instructions/item > 1500.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 100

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
    assert d == 14
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    w0 = np.zeros(C, np.float32)
    w = np.zeros((d, 256, C), np.float32)
    v = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)

    params = [w0, w, v]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            scores = w0[None, :].astype(np.float32)
            for j in range(d):
                scores += w[j, xb[:, j], :]

            sum_v = np.zeros((B, K, C), np.float32)
            sum_sq_v = np.zeros((B, K, C), np.float32)
            for j in range(d):
                vj = v[j, xb[:, j], :, :]
                sum_v += vj
                sum_sq_v += vj * vj
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_sq_v, axis=1)
            scores += interaction

            scores_max = np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            grad_w0 = np.sum(grad_scores, axis=0).astype(np.float32)
            grad_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(grad_w[j], xb[:, j], grad_scores)
            grad_w = grad_w.astype(np.float32)

            grad_v = np.zeros_like(v)
            for j in range(d):
                vj = v[j, xb[:, j], :, :]
                diff = sum_v - vj
                gv = diff * grad_scores[:, None, :]
                for f in range(K):
                    for c in range(C):
                        np.add.at(grad_v[j, :, f, c], xb[:, j], gv[:, f, c])
            grad_v = grad_v.astype(np.float32)

            grad_w0 += L2 * w0
            grad_w += L2 * w
            grad_v += L2 * v

            grads = [grad_w0, grad_w, grad_v]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_state = state[i]
                m *= 0.9; m += 0.1 * gr
                v_state *= 0.999; v_state += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_state / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x464D4231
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *w0 = (float *)(wb + 16);
    float *w = (float *)(wb + 16 + 4L * C);
    float *v = (float *)(wb + 16 + 4L * (C + (long)d * 256 * C));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {w0[0], w0[1]};
        float sum_v[2][4] = {{0}};
        float sum_sq_v[2][4] = {{0}};

        for (int j = 0; j < d; j++) {
            unsigned char v_idx = xi[j];
            long base_w = ((long)j * 256 + v_idx) * C;
            scores[0] += w[base_w + 0];
            scores[1] += w[base_w + 1];

            long base_v = ((long)j * 256 + v_idx) * K * C;
            for (int f = 0; f < K; f++) {
                float v0 = v[base_v + f * C + 0];
                float v1 = v[base_v + f * C + 1];
                sum_v[0][f] += v0;
                sum_v[1][f] += v1;
                sum_sq_v[0][f] += v0 * v0;
                sum_sq_v[1][f] += v1 * v1;
            }
        }

        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                scores[c] += 0.5f * (sum_v[c][f] * sum_v[c][f] - sum_sq_v[c][f]);
            }
        }

        best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```