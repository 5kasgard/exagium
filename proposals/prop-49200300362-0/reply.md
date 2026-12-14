```hypothesis
Family: label-quad1 (per-class rank-1 quadratic + linear on z-scored pixels).
Why: Optdigits pixels have strong local pairwise interactions (strokes). A rank-1 quadratic term per class
captures the dominant interaction pattern at ~4k ops/item (vs label-linear's ~640, label-mlp16's ~1.2k).
Expect to beat label-linear (0.9613) and approach label-mlp16 (0.9770) with lower cost than label-mlp2l.
Failure: If dev accuracy ≤ 0.962, the quadratic term adds no value for this task.
```
```python
import json, math, struct, sys

import numpy as np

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

    # z-score per feature (all ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    Z = (X.astype(np.float64) - mu) * inv_sd  # (n, d)
    Z = Z.astype(np.float32)

    n = Z.shape[0]
    # params: W[d, C], U[d, C], b[C]
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    U = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32) * 0.01  # small init for quad
    b = np.zeros(C, np.float32)
    params = [W, U, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # scores = z @ W + 0.5 * ((z @ U)^2 - sum_j (z_j * U_j)^2) + b
            lin = z @ W + b
            u_z = z @ U  # (batch, C)
            u_z_sq = (z * z) @ (U * U)  # (batch, C)
            quad = 0.5 * (u_z * u_z - u_z_sq)
            logits = lin + quad
            g = softmax_grad(logits, yy)  # (batch, C)
            # gradients
            # dL/dW = z.T @ g + L2 * W
            grad_W = z.T @ g + L2 * W
            # dL/dU: quad = 0.5*( (zU)^2 - z^2 U^2 )
            # d(quad)/dU = (zU) * z - z^2 * U  (broadcast)
            # g_quad = g * d(quad)/dU
            # d(quad)_ic / dU_jc = (sum_k z_ik U_kc) * z_ij - z_ij^2 U_jc
            # So grad_U_jc = sum_i g_ic * (u_z_ic * z_ij - z_ij^2 * U_jc)
            # = z.T @ (g * u_z) - (z*z).T @ (g * U)
            grad_U = z.T @ (g * u_z) - (z * z).T @ (g * U) + L2 * U
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_U, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export: magic, d, C, mu[d], inv_sd[d], W[d*C], U[d*C], b[C]
    magic = 0x51554144  # 'QUAD'
    out = struct.pack("<3i", magic, d, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += U.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    size_t expected = 12 + 4L * (2L * d + 2L * d * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *inv_sd = mu + d;
    const float *W = inv_sd + d;
    const float *U = W + (long)d * C;
    const float *b = U + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lin = calloc(C, sizeof(float));
    float *u_sum = calloc(C, sizeof(float));
    float *u_sq_sum = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) { lin[c] = b[c]; u_sum[c] = 0.0f; u_sq_sum[c] = 0.0f; }
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mu[j]) * inv_sd[j];
            for (int c = 0; c < C; c++) {
                float w = W[(long)j * C + c];
                float u = U[(long)j * C + c];
                lin[c] += z * w;
                float uz = z * u;
                u_sum[c] += uz;
                u_sq_sum[c] += uz * uz;
            }
        }
        float best_score = -1e30f; unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float quad = 0.5f * (u_sum[c] * u_sum[c] - u_sq_sum[c]);
            float score = lin[c] + quad;
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```