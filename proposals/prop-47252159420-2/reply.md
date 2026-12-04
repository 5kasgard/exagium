```hypothesis
Family: label-fm (Factorization Machine with k=8 embeddings per field-value).
Why: Adult income has strong feature interactions (e.g., education×occupation, capital-gain×hours); FM captures pairwise interactions in O(d·k) time, beating linear models while staying faster than MLP/GBDT.
Failure: If dev accuracy ≤0.8524 (label-linear) or Ir/item >2500, interactions don't justify cost.
```
```python
import json, math, struct, sys
import numpy as np

K = 8
LR = np.float32(0.01)
L2 = np.float32(1e-4)
BATCH = 256
EPOCHS = 20
SEED = 1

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
    n, d = X.shape
    assert d == 14
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    b = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_b = np.float32(0.0); v_b = np.float32(0.0)
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    beta1 = np.float32(0.9); beta2 = np.float32(0.999); eps = np.float32(1e-8)
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx].astype(np.float32)
            B = len(yb)

            lin = b
            for j in range(d):
                lin += W[j, xb[:, j]]

            vecs = V[np.arange(d), xb.T].transpose(1, 0, 2)

            sum_v = np.sum(vecs, axis=1, dtype=np.float32)
            sum_v2 = np.sum(vecs * vecs, axis=1, dtype=np.float32)
            inter = np.float32(0.5) * np.sum(sum_v * sum_v - sum_v2, axis=1, dtype=np.float32)

            logit = lin + inter
            prob = np.float32(1.0) / (np.float32(1.0) + np.exp(-logit))
            grad_logit = prob - yb

            db = np.mean(grad_logit, dtype=np.float32)
            dW = np.zeros_like(W)
            for j in range(d):
                np.add.at(dW[j], xb[:, j], grad_logit)
            dW = (dW / np.float32(B)).astype(np.float32)

            dV = np.zeros_like(V)
            for j in range(d):
                g = grad_logit[:, None] * (sum_v - vecs[:, j, :])
                np.add.at(dV[j], xb[:, j], g)
            dV = (dV / np.float32(B)).astype(np.float32)

            dW += L2 * W
            dV += L2 * V
            db += L2 * b

            t += 1
            m_b = beta1 * m_b + (np.float32(1.0) - beta1) * db
            v_b = beta2 * v_b + (np.float32(1.0) - beta2) * db * db
            m_b_hat = m_b / (np.float32(1.0) - beta1 ** t)
            v_b_hat = v_b / (np.float32(1.0) - beta2 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

            m_W = beta1 * m_W + (np.float32(1.0) - beta1) * dW
            v_W = beta2 * v_W + (np.float32(1.0) - beta2) * dW * dW
            m_W_hat = m_W / (np.float32(1.0) - beta1 ** t)
            v_W_hat = v_W / (np.float32(1.0) - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            m_V = beta1 * m_V + (np.float32(1.0) - beta1) * dV
            v_V = beta2 * v_V + (np.float32(1.0) - beta2) * dV * dV
            m_V_hat = m_V / (np.float32(1.0) - beta1 ** t)
            v_V_hat = v_V / (np.float32(1.0) - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", b)
    out += W.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float bias = *ptr++;
    float *W = ptr; ptr += d * 256;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[8], sum_v2[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int j = 0; j < d; j++) logit += W[j * 256 + xi[j]];

        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            float *v = V + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```