```hypothesis
Family: label-fm (Factorization Machine on 14 pre-binned features, k=8).
Why: Adult has strong pairwise interactions (e.g., education×occupation, marital-status×sex) that linear models miss. FM captures all 91 pairwise interactions via 8-d embeddings per feature value, adding only ~700 FLOPs/item over linear. The 255-bin quantization makes every feature categorical, so a single embedding table per feature suffices.
Failure signal: Dev accuracy ≤ label-linear (0.8524) or inference cost > 2× label-linear.
```

```python
"""Factorization Machine for tabular classification (binary). All 14 features are 0-255 categorical.
Exports: magic 0x464D0001, d, k, C=2, bias, W[d,256], V[d,256,k] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params
    bias = np.float32(0.0)
    W = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsz = xb.shape[0]

            # forward: logit = bias + sum_i W[i,xi] + sum_{i<j} dot(V[i,xi], V[j,xj])
            logits = np.full(bsz, bias, np.float32)
            # linear part
            for i in range(d):
                logits += W[i, xb[:, i]]
            # FM part: gather embeddings (b, d, K)
            emb = V[np.arange(d), xb.T]  # (d, b, K)
            emb = emb.transpose(1, 0, 2)  # (b, d, K)
            # pairwise dots
            for i in range(d):
                vi = emb[:, i, :]  # (b, K)
                for j in range(i + 1, d):
                    logits += np.sum(vi * emb[:, j, :], axis=1)

            # gradient of loss wrt logit: sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)  # (b,)

            # gradients
            g_bias = np.mean(grad_logit)
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)

            for i in range(d):
                xi = xb[:, i]
                # dlogit/dW[i,xi] = 1
                np.add.at(gW[i], xi, grad_logit)
                # dlogit/dV[i,xi] = sum_{j!=i} V[j,xj]
                # accumulate for each sample
                vi = emb[:, i, :]  # (b, K)
                sum_others = np.zeros((bsz, K), np.float32)
                for j in range(d):
                    if j != i:
                        sum_others += emb[:, j, :]
                for f in range(K):
                    np.add.at(gV[i, :, f], xi, grad_logit * sum_others[:, f])

            # L2 regularization
            gW += L2 * W
            gV += L2 * V

            t += 1
            # Adam updates
            def adam_step(param, grad, m, v):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

            bias -= LR * (m_bias * beta1 + (1 - beta1) * g_bias) / (1 - beta1 ** t) / (np.sqrt(v_bias * beta2 + (1 - beta2) * g_bias * g_bias) / (1 - beta2 ** t) + eps)
            m_bias = m_bias * beta1 + (1 - beta1) * g_bias
            v_bias = v_bias * beta2 + (1 - beta2) * g_bias * g_bias

            adam_step(W, gW, mW, vW)
            adam_step(V, gV, mV, vV)

    # pack weights
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * weights: magic 0x464D0001, d, k, C=2, bias, W[d][256], V[d][256][k] (float32 LE).
 * Each input record: d bytes. Output: 1 byte class (0/1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * K);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        // linear + gather embeddings
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += W[(long)j * 256 + v];
            const float *vsrc = V + ((long)j * 256 + v) * K;
            float *vdst = emb + (long)j * K;
            for (int f = 0; f < K; f++) vdst[f] = vsrc[f];
        }
        // pairwise dot products
        for (int i1 = 0; i1 < d; i1++) {
            float *vi = emb + (long)i1 * K;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                float *vj = emb + (long)i2 * K;
                for (int f = 0; f < K; f++) logit += vi[f] * vj[f];
            }
        }
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```