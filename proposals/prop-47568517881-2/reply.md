```hypothesis
Family: label-fm (Factorization Machine, rank 4). It models all pairwise feature interactions via low-rank embeddings, which are known to be crucial for tabular data like Adult (e.g., education×occupation, age×hours-per-week). With only ~130 KB weights and O(d·k) inference (d=14, k=4), it should surpass label-linear's 0.8524 accuracy while staying well below label-mlp16's 2325 Ir/item. Failure: dev accuracy ≤ 0.8524 or Ir/item > 2000.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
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
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    enc = []
    offsets = [0]
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).reshape(-1, 1).astype(np.float32)
            enc.append(E)
            offsets.append(offsets[-1] + 1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            offsets.append(offsets[-1] + len(vals))

    D = offsets[-1]
    n = X.shape[0]

    Z = np.zeros((n, D), np.float32)
    for j in range(d):
        Z[:, offsets[j]:offsets[j+1]] = enc[j][X[:, j]]

    w0 = 0.0
    w = np.zeros(D, np.float32)
    V = (rng.uniform(-1, 1, (D, K)) * math.sqrt(6.0 / D)).astype(np.float32)

    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Z[idx]
            yy = y[idx]
            B = len(yy)

            linear = z @ w
            ZV = z @ V
            term1 = ZV * ZV
            z_sq = z * z
            V_sq = V * V
            term2 = z_sq @ V_sq
            pairwise = 0.5 * np.sum(term1 - term2, axis=1)
            scores = linear + pairwise + w0

            p = 1.0 / (1.0 + np.exp(-scores))
            g = p - yy

            dw = z.T @ g + L2 * w
            dw0 = np.sum(g)
            dV = z.T @ (g[:, None] * ZV) - (z_sq.T @ g)[:, None] * V + L2 * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * (dw * dw)
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * (dV * dV)
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

            m_w0 = beta1 * m_w0 + (1 - beta1) * dw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (dw0 * dw0)
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

    lin_table = np.zeros((d, 256), np.float32)
    emb_table = np.zeros((d, 256, K), np.float32)
    emb_sq_table = np.zeros((d, 256, K), np.float32)

    V_sq = V * V
    for j in range(d):
        E = enc[j]
        lin_table[j] = E @ w[offsets[j]:offsets[j+1]]
        emb_table[j] = E @ V[offsets[j]:offsets[j+1]]
        emb_sq_table[j] = E @ V_sq[offsets[j]:offsets[j+1]]

    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    for j in range(d):
        for v in range(256):
            out += struct.pack("<f", lin_table[j, v])
            out += emb_table[j, v].astype("<f4").tobytes()
            out += emb_sq_table[j, v].astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || K > 16 || d != 14) { fprintf(stderr, "bad weights params\n"); return 3; }

    long expected = 16 + 4 + (long)d * 256 * (1 + 2*K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float w0 = *ptr++;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(K, sizeof(float));
    float *emb_sq_sum = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = w0;
        memset(emb_sum, 0, K * sizeof(float));
        memset(emb_sq_sum, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            float *entry = ptr + (long)j * 256 * (1 + 2*K) + v * (1 + 2*K);
            linear_sum += entry[0];
            for (int f = 0; f < K; f++) {
                emb_sum[f] += entry[1 + f];
                emb_sq_sum[f] += entry[1 + K + f];
            }
        }

        float pairwise = 0.0f;
        for (int f = 0; f < K; f++) {
            float diff = emb_sum[f] * emb_sum[f] - emb_sq_sum[f];
            pairwise += diff;
        }
        pairwise *= 0.5f;

        float score = linear_sum + pairwise;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```