```hypothesis
Factorization Machine (FM) with binary logistic loss and embedding dimension K=8.
Adult income has strong pairwise interactions (education×occupation, marital-status×relationship)
that linear models miss. FM captures all O(k²) interactions in O(kK) time/space.
Inference: ~14·K FMAs (K=8 → ~112) vs MLP16's ~2400; weights ~130 KB.
Failure mode: if K=8 is too small or interactions don't help, accuracy ≤ label-linear (0.8524).
```
```python
import json, math, struct, sys
import numpy as np

K = 8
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 14

    rng = np.random.default_rng(SEED)

    encoders = []
    expanded_sizes = []
    for j, t in enumerate(card["input"]["types"]):
        col = X_bytes[:, j]
        if t == "ordinal":
            vals = col.astype(np.float64)
            mu, sd = vals.mean(), vals.std() or 1.0
            z_scores = ((np.arange(256) - mu) / sd).astype(np.float32)
            encoders.append(('ordinal', mu, sd, z_scores))
            expanded_sizes.append(1)
        else:
            unique_vals = np.unique(col)
            mapping = np.full(256, -1, dtype=np.int32)
            mapping[unique_vals] = np.arange(len(unique_vals))
            encoders.append(('categorical', unique_vals, mapping))
            expanded_sizes.append(len(unique_vals))

    k = sum(expanded_sizes)
    col_offsets = np.cumsum([0] + expanded_sizes[:-1])

    w0 = np.float32(0.0)
    w = np.zeros(k, np.float32)
    V = (rng.normal(0, 0.01, (k, K)).astype(np.float32))

    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            bs = len(idx)

            Z = np.zeros((bs, k), np.float32)
            for j in range(d):
                vals = Xb[:, j]
                enc = encoders[j]
                off = col_offsets[j]
                if enc[0] == 'ordinal':
                    _, _, _, z_scores = enc
                    Z[:, off] = z_scores[vals]
                else:
                    _, _, mapping = enc
                    mapped = mapping[vals]
                    valid = mapped >= 0
                    rows = np.where(valid)[0]
                    Z[rows, off + mapped[valid]] = 1.0

            ZV = Z @ V
            ZV2 = Z @ (V * V)
            linear_part = Z @ w
            scores = w0 + linear_part + 0.5 * np.sum(ZV * ZV - ZV2, axis=1)

            p = 1.0 / (1.0 + np.exp(-scores))
            grad = (p - yb).astype(np.float32)

            ZT_grad = Z.T @ grad
            S = ZV
            grad_S = grad[:, None] * S
            ZT_grad_S = Z.T @ grad_S
            dV = ZT_grad_S - np.outer(ZT_grad, np.ones(K)) * V + L2 * V
            dw = ZT_grad + L2 * w
            dw0 = np.sum(grad)

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * dw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * dw0 * dw0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * dw * dw
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * dV * dV
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    linear_table = np.zeros((d, 256), np.float32)
    emb_table = np.zeros((d, 256, K), np.float32)
    for j in range(d):
        enc = encoders[j]
        off = col_offsets[j]
        if enc[0] == 'ordinal':
            _, _, _, z_scores = enc
            for v in range(256):
                z = z_scores[v]
                linear_table[j, v] = w[off] * z
                emb_table[j, v] = V[off] * z
        else:
            _, _, mapping = enc
            for v in range(256):
                idx = mapping[v]
                if idx >= 0:
                    ei = off + idx
                    linear_table[j, v] = w[ei]
                    emb_table[j, v] = V[ei]

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, k)
    out += struct.pack("<f", w0)
    out += linear_table.astype("<f4").tobytes()
    out += emb_table.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], k = hd[3];
    if (d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }

    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * K * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float w0 = *ptr++;
    float *linear_table = ptr; ptr += (long)d * 256;
    float *emb_table = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld len %u != %d\n", i, len, d); return 3; }

        float linear_sum = w0;
        memset(emb_sum, 0, sizeof(float) * K);
        memset(emb_sq_sum, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear_sum += linear_table[(long)j * 256 + v];
            float *emb_row = emb_table + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float e = emb_row[f];
                emb_sum[f] += e;
                emb_sq_sum[f] += e * e;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++)
            interaction += (emb_sum[f] * emb_sum[f] - emb_sq_sum[f]) * 0.5f;

        unsigned char pred = (linear_sum + interaction > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(emb_sum); free(emb_sq_sum);
    return 0;
}
```