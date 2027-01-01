```hypothesis
GA^2M (Generalized Additive Model with pairwise interactions) using low-rank (R=1) factors for only the top K=20 feature pairs selected by residual variance on the tuning split. Pure GAM (gam family) reaches 0.8641 at 447 ins/item; adding 20 rank-1 interactions adds ~40 lookups+multiplies/item, staying under 1000 ins/item while capturing non-additive effects that linear/GAM models miss. The fm family (0.8680) proves pairwise interactions help; GA^2M's per-pair factors are more expressive than FM's shared embeddings. Failure: dev accuracy ≤ 0.8641 (no gain over GAM) or instructions > 2000/item.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR_UNARY = 0.1
LR_INTER = 0.05
L2 = 1e-4
BATCH = 256
UNARY_EPOCHS = 20
JOINT_EPOCHS = 30
K = 20
R = 1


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
    d = X.shape[1]
    n = X.shape[0]
    C = card["classes"]
    assert C == 2

    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    unary = np.zeros((d, 256), dtype=np.float32)
    bias = np.float32(0.0)
    m_unary = np.zeros_like(unary)
    v_unary = np.zeros_like(unary)
    m_bias = np.float32(0.0)
    v_bias = np.float32(0.0)
    t = 0

    for epoch in range(UNARY_EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            xb = X_train[idx]
            yb = y_train[idx]
            bs = len(yb)

            logits = bias + np.sum(unary[np.arange(d)[:, None], xb.T], axis=0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)

            g_bias = grad.mean()
            g_unary = np.zeros_like(unary)
            for j in range(d):
                np.add.at(g_unary[j], xb[:, j], grad)
            g_unary /= bs
            g_unary += L2 * unary

            t += 1
            m_unary = 0.9 * m_unary + 0.1 * g_unary
            v_unary = 0.999 * v_unary + 0.001 * g_unary * g_unary
            m_hat = m_unary / (1 - 0.9 ** t)
            v_hat = v_unary / (1 - 0.999 ** t)
            unary -= LR_UNARY * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat_b = m_bias / (1 - 0.9 ** t)
            v_hat_b = v_bias / (1 - 0.999 ** t)
            bias -= LR_UNARY * m_hat_b / (np.sqrt(v_hat_b) + 1e-8)

    val_logits = bias + np.sum(unary[np.arange(d)[:, None], X_val.T], axis=0)
    val_p = 1.0 / (1.0 + np.exp(-val_logits))
    val_residual = y_val - val_p

    pair_scores = []
    for j in range(d):
        for k in range(j + 1, d):
            sum_res = np.zeros((256, 256), dtype=np.float32)
            count = np.zeros((256, 256), dtype=np.int32)
            vj = X_val[:, j]
            vk = X_val[:, k]
            np.add.at(sum_res, (vj, vk), val_residual)
            np.add.at(count, (vj, vk), 1)
            with np.errstate(divide='ignore', invalid='ignore'):
                mean_res = np.where(count > 0, sum_res / count, 0.0)
            occupied = count > 0
            var = np.var(mean_res[occupied]) if occupied.sum() > 1 else 0.0
            pair_scores.append((var, j, k))

    pair_scores.sort(reverse=True, key=lambda x: x[0])
    selected = pair_scores[:K]
    inter_j = np.array([p[1] for p in selected], dtype=np.int32)
    inter_k = np.array([p[2] for p in selected], dtype=np.int32)

    inter_A = np.zeros((K, 256, R), dtype=np.float32)
    inter_B = np.zeros((K, 256, R), dtype=np.float32)
    m_A = np.zeros_like(inter_A)
    v_A = np.zeros_like(inter_A)
    m_B = np.zeros_like(inter_B)
    v_B = np.zeros_like(inter_B)

    for epoch in range(JOINT_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            logits = bias + np.sum(unary[np.arange(d)[:, None], xb.T], axis=0)
            for ii in range(K):
                j = inter_j[ii]
                k = inter_k[ii]
                a = inter_A[ii, xb[:, j], :]
                b = inter_B[ii, xb[:, k], :]
                logits += np.sum(a * b, axis=1)

            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)

            g_bias = grad.mean()
            g_unary = np.zeros_like(unary)
            for j in range(d):
                np.add.at(g_unary[j], xb[:, j], grad)
            g_unary /= bs
            g_unary += L2 * unary

            g_A = np.zeros_like(inter_A)
            g_B = np.zeros_like(inter_B)
            for ii in range(K):
                j = inter_j[ii]
                k = inter_k[ii]
                b_val = inter_B[ii, xb[:, k], :]
                a_val = inter_A[ii, xb[:, j], :]
                for r in range(R):
                    np.add.at(g_A[ii, :, r], xb[:, j], grad * b_val[:, r])
                    np.add.at(g_B[ii, :, r], xb[:, k], grad * a_val[:, r])
            g_A /= bs
            g_B /= bs
            g_A += L2 * inter_A
            g_B += L2 * inter_B

            t += 1
            m_unary = 0.9 * m_unary + 0.1 * g_unary
            v_unary = 0.999 * v_unary + 0.001 * g_unary * g_unary
            m_hat = m_unary / (1 - 0.9 ** t)
            v_hat = v_unary / (1 - 0.999 ** t)
            unary -= LR_UNARY * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat_b = m_bias / (1 - 0.9 ** t)
            v_hat_b = v_bias / (1 - 0.999 ** t)
            bias -= LR_UNARY * m_hat_b / (np.sqrt(v_hat_b) + 1e-8)

            m_A = 0.9 * m_A + 0.1 * g_A
            v_A = 0.999 * v_A + 0.001 * g_A * g_A
            m_hat_A = m_A / (1 - 0.9 ** t)
            v_hat_A = v_A / (1 - 0.999 ** t)
            inter_A -= LR_INTER * m_hat_A / (np.sqrt(v_hat_A) + 1e-8)

            m_B = 0.9 * m_B + 0.1 * g_B
            v_B = 0.999 * v_B + 0.001 * g_B * g_B
            m_hat_B = m_B / (1 - 0.9 ** t)
            v_hat_B = v_B / (1 - 0.999 ** t)
            inter_B -= LR_INTER * m_hat_B / (np.sqrt(v_hat_B) + 1e-8)

    out = struct.pack("<5i", 0x47414D32, d, K, R, 0)
    out += inter_j.astype("<i4").tobytes()
    out += inter_k.astype("<i4").tobytes()
    out += unary.astype("<f4").tobytes()
    out += inter_A.astype("<f4").tobytes()
    out += inter_B.astype("<f4").tobytes()
    out += struct.pack("<f", bias)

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
    if (nw < 20 || hd[0] != 0x47414D32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], R = hd[3];
    if (d != 14 || K < 0 || K > 91 || R < 1 || R > 4) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 20L + 8L * K + 4L * ((long)d * 256 + 2L * K * 256 * R + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    int32_t *inter_j = (int32_t *)(wb + 20);
    int32_t *inter_k = inter_j + K;
    float *unary = (float *)(wb + 20 + 8 * K);
    float *inter_A = unary + (long)d * 256;
    float *inter_B = inter_A + (long)K * 256 * R;
    float *bias = inter_B + (long)K * 256 * R;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        for (int j = 0; j < d; j++) {
            logit += unary[(long)j * 256 + xi[j]];
        }
        for (int ii = 0; ii < K; ii++) {
            int j = inter_j[ii];
            int k = inter_k[ii];
            float sum = 0.0f;
            for (int r = 0; r < R; r++) {
                float a = inter_A[((long)ii * 256 + xi[j]) * R + r];
                float b = inter_B[((long)ii * 256 + xi[k]) * R + r];
                sum += a * b;
            }
            logit += sum;
        }

        float p = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```