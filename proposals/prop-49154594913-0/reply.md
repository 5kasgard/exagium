```hypothesis
Factorization Machine (FM) with 2 latent dimensions per class captures pairwise pixel interactions crucial for digit shapes, adding only O(K*d) parameters and compute over linear. On optdigits, FM should beat label-linear (0.9613) by modeling stroke continuities, while inference cost stays near 2x linear (~10k Ir/item). Failure: if accuracy <= label-linear or cost > label-mlp16.
```
```python
import json, math, struct, sys
import numpy as np

K = 2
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Encoding: z-score per feature
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    n = Z.shape[0]

    # Parameters
    w = rng.normal(0, 0.01, (C, d)).astype(np.float32)
    v = rng.normal(0, 0.01, (C, d, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [w, v, bias]
    m = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            if len(idx) == 0:
                continue
            Zb = Z[idx]
            yy = y[idx]
            B = len(idx)

            scores = np.zeros((B, C), np.float32)
            vecs = np.zeros((B, C, K), np.float32)
            sqs = np.zeros((B, C), np.float32)
            for c in range(C):
                lin = Zb @ w[c] + bias[c]
                vec = Zb @ v[c]
                sq = (Zb**2) @ (v[c]**2).sum(axis=1)
                inter = 0.5 * ((vec**2).sum(axis=1) - sq)
                scores[:, c] = lin + inter
                vecs[:, c] = vec
                sqs[:, c] = sq

            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = (probs / B).astype(np.float32)

            grad_w = np.zeros_like(w)
            grad_v = np.zeros_like(v)
            grad_bias = np.zeros_like(bias)

            for c in range(C):
                g = grad_scores[:, c]
                grad_w[c] = Zb.T @ g + L2 * w[c]
                grad_bias[c] = g.sum()
                vec_c = vecs[:, c]
                term1 = (Zb.T @ (g[:, None] * vec_c)).astype(np.float32)
                term2 = ((Zb**2).T @ g).astype(np.float32)
                grad_v[c] = term1 - v[c] * term2[:, None] + L2 * v[c]

            t += 1
            grads = [grad_w, grad_v, grad_bias]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9
                m[i] += 0.1 * gr
                v_adam[i] *= 0.999
                v_adam[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v_adam[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables
    linear_T = np.zeros((C, d, 256), np.float32)
    vec_T = np.zeros((C, d, 256, K), np.float32)
    sq_T = np.zeros((C, d, 256), np.float32)

    for j in range(d):
        mu_j = mu[j]
        sd_j = sd[j]
        for v_val in range(256):
            enc = (v_val - mu_j) / sd_j
            for c in range(C):
                linear_T[c, j, v_val] = w[c, j] * enc
                for u in range(K):
                    vec_T[c, j, v_val, u] = v[c, j, u] * enc
                sq_T[c, j, v_val] = enc * enc * (v[c, j]**2).sum()

    magic = 0x464D3230
    out = struct.pack("<4i", magic, d, C, K)
    out += linear_T.astype("<f4").tobytes()
    out += vec_T.astype("<f4").tobytes()
    out += sq_T.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3230) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * C * d * 256 * (2 + K) + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear_T = (const float *)(hd + 4);
    const float *vec_T = linear_T + (long)C * d * 256;
    const float *sq_T = vec_T + (long)C * d * 256 * K;
    const float *bias = sq_T + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc_vec = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;

        for (int c = 0; c < C; c++) {
            float acc_lin = bias[c];
            for (int u = 0; u < K; u++) acc_vec[u] = 0.0f;
            float acc_sq = 0.0f;

            for (int j = 0; j < d; j++) {
                int v = xi[j];
                long base = ((long)c * d + j) * 256 + v;
                acc_lin += linear_T[base];
                long vec_base = base * K;
                for (int u = 0; u < K; u++) acc_vec[u] += vec_T[vec_base + u];
                acc_sq += sq_T[base];
            }

            float vec_norm_sq = 0.0f;
            for (int u = 0; u < K; u++) vec_norm_sq += acc_vec[u] * acc_vec[u];
            float score = acc_lin + 0.5f * (vec_norm_sq - acc_sq);

            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    free(acc_vec);
    return 0;
}
```