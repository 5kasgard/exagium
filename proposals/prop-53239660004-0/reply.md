```hypothesis
Family: label-fm (Factorization Machine with learned embeddings for all 14×256 feature values).
Why: Explicitly models all pairwise feature interactions via low-rank factorization (O(d·k) not O(d²)), which captures combinatorial effects in tabular data that trees/linear models miss; 14 features × 16 factors = 224 multiply-adds/item → far faster than GBDT (7570 Ir/item).
Failure signal: If dev accuracy < 0.860 (below label-gbdt's 0.8664), the factorized interactions are insufficient for this dataset's structure.
```

```python
import json, math, struct, sys
import numpy as np

K = 16
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 50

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    W = np.zeros((d, 256), dtype=np.float32)
    bias = np.float32(math.log((y.mean() + 1e-8) / (1 - y.mean() + 1e-8)))

    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.float32(0), np.float32(0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx = np.arange(n)

    for epoch in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            b = len(batch_idx)
            if b == 0:
                continue
            Xb = X[batch_idx]
            yb = y[batch_idx]

            e = np.stack([V[j, Xb[:, j], :] for j in range(d)], axis=1)
            linear = bias + sum(W[j, Xb[:, j]] for j in range(d))
            s_sum = e.sum(axis=1)
            s_sq = (e * e).sum(axis=1)
            interaction = 0.5 * ((s_sum * s_sum - s_sq).sum(axis=1))
            logit = linear + interaction

            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb) / b

            dbias = grad_logit.sum()

            dW = np.zeros_like(W)
            dV = np.zeros_like(V)

            for j in range(d):
                dW[j] += np.bincount(Xb[:, j], weights=grad_logit, minlength=256)

            grad_e = grad_logit[:, None, None] * (s_sum[:, None, :] - e)
            for j in range(d):
                idx_j = Xb[:, j]
                for f in range(K):
                    dV[j, :, f] += np.bincount(idx_j, weights=grad_e[:, j, f], minlength=256)

            dV += 2 * L2 * V
            dW += 2 * L2 * W

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * (dV * dV)
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

            m_W = beta1 * m_W + (1 - beta1) * dW
            v_W = beta2 * v_W + (1 - beta2) * (dW * dW)
            W -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

            m_b = beta1 * m_b + (1 - beta1) * dbias
            v_b = beta2 * v_b + (1 - beta2) * (dbias * dbias)
            bias -= LR * (m_b / (1 - beta1 ** t)) / (np.sqrt(v_b / (1 - beta2 ** t)) + eps)

    magic = 0x464D5442
    out = struct.pack("<4i", magic, d, K, C)
    out += V.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * K + (long)d * 256 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *V = (const float *)(hd + 4);
    const float *W = V + (long)d * 256 * K;
    float bias = *(W + (long)d * 256);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        float sum_e[64], sum_e_sq[64];
        for (int f = 0; f < K; f++) { sum_e[f] = 0.0f; sum_e_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += W[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vj[f];
                sum_e[f] += val;
                sum_e_sq[f] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++)
            interaction += 0.5f * (sum_e[f] * sum_e[f] - sum_e_sq[f]);

        pred = (linear + interaction > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```