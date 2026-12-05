```hypothesis
Propose label-fm: a factorization machine with pairwise feature interactions (embedding dim 8).
Adult income prediction benefits from feature crosses (e.g., education × occupation).
FM adds O(d·k) parameters and inference cost, staying fast. If dev accuracy ≤ 0.8524 (label-linear)
or instructions/item exceed label-linear by >2×, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

EMBED_DIM = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 10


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
    rng = np.random.default_rng(SEED)

    # parameters
    bias = np.log((y == 1).sum() / (y == 0).sum()).astype(np.float32)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, EMBED_DIM))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = len(yb)

            # forward
            scores = np.full(bsz, bias, dtype=np.float32)
            sum_v = np.zeros((bsz, EMBED_DIM), dtype=np.float32)
            sum_v2 = np.zeros((bsz, EMBED_DIM), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                scores += linear[j, vals]
                sum_v += embed[j, vals]
                sum_v2 += embed[j, vals] ** 2
            scores += 0.5 * np.sum(sum_v ** 2 - sum_v2, axis=1)
            probs = 1.0 / (1.0 + np.exp(-scores))
            g = probs - yb  # gradient of loss wrt score

            # backward
            dbias = g.mean()
            dlinear = np.zeros_like(linear)
            dembed = np.zeros_like(embed)

            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(dlinear[j], vals, g)
                # embedding gradient: g_i * (sum_v[i,f] - embed[j,vals[i],f])
                for f in range(EMBED_DIM):
                    # vectorized: for each sample i, add g[i] * (sum_v[i,f] - embed[j,vals[i],f])
                    diff = g * (sum_v[:, f] - embed[j, vals, f])
                    np.add.at(dembed[j, :, f], vals, diff)

            # L2 regularization
            dlinear += L2 * linear
            dembed += L2 * embed

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * (dbias * dbias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlinear
            v_lin = beta2 * v_lin + (1 - beta2) * (dlinear * dlinear)
            m_hat_lin = m_lin / (1 - beta1 ** t)
            v_hat_lin = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + eps)

            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * dembed
            v_emb = beta2 * v_emb + (1 - beta2) * (dembed * dembed)
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            embed -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # write weights
    magic = 0x464D3132  # "FM12"
    out = struct.pack("<4i", magic, d, EMBED_DIM, 2)  # C=2 for binary but we use single score
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N */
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
    if (hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(wb + 16);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = *bias;
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_v2, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            score += linear[(long)j * 256 + val];
            const float *e = embed + ((long)j * 256 + val) * k;
            for (int f = 0; f < k; f++) {
                float v = e[f];
                sum_v[f] += v;
                sum_v2[f] += v * v;
            }
        }
        for (int f = 0; f < k; f++) score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```