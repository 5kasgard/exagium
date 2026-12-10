```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss. A field-aware FM with K=4 latent factors per class learns all pairwise interactions via low-rank embeddings, adding only ~36K parameters (vs ~3.6K for linear) while keeping inference at O(d·K·C) ≈ 110 FLOPs/item — faster than MLP. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1500 (2× linear), the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 100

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
    d, C, n = card["input"]["bytes"], card["classes"], X.shape[0]
    rng = np.random.default_rng(SEED)

    w = np.zeros((d, 256, C), np.float32)
    V = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [w, V, b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(idx)

            sum_f = np.zeros((B, K, C), np.float32)
            sum_sq_f = np.zeros((B, K, C), np.float32)
            for j in range(d):
                Vj = V[j, xb[:, j]]
                sum_f += Vj
                sum_sq_f += Vj * Vj
            interaction = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)

            linear = np.zeros((B, C), np.float32)
            for j in range(d):
                linear += w[j, xb[:, j]]
            scores = b + interaction + linear

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dL = probs / B

            db = dL.sum(axis=0)
            dw = np.zeros_like(w)
            dV = np.zeros_like(V)
            for j in range(d):
                v_idx = xb[:, j]
                np.add.at(dw[j], v_idx, dL)
                grad_count = np.zeros((256, C), np.float32)
                np.add.at(grad_count, v_idx, dL)
                weighted = dL[:, None, :] * sum_f
                grad_sum_f = np.zeros((256, K, C), np.float32)
                np.add.at(grad_sum_f, v_idx, weighted)
                dV[j] = grad_sum_f - V[j] * grad_count[:, None, :] + L2 * V[j]
                dw[j] += L2 * w[j]

            grads = [dw, dV, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += w.astype("<f4").tobytes() + V.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected_floats = (long)d * 256 * C + (long)d * 256 * K * C + C;
    if (nw != 16 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *w = ptr; ptr += (long)d * 256 * C;
    float *V = ptr; ptr += (long)d * 256 * K * C;
    float *b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * K * C);
    float *sum_sq_f = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int fc = 0; fc < K * C; fc++) { sum_f[fc] = 0.0f; sum_sq_f[fc] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = ((long)j * 256 + v) * K * C;
            for (int fc = 0; fc < K * C; fc++) {
                float val = V[base + fc];
                sum_f[fc] += val;
                sum_sq_f[fc] += val * val;
            }
            long wbase = ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += w[wbase + c];
        }

        for (int f = 0; f < K; f++)
            for (int c = 0; c < C; c++) {
                int fc = f * C + c;
                float sf = sum_f[fc], ssf = sum_sq_f[fc];
                scores[c] += 0.5f * (sf * sf - ssf);
            }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```