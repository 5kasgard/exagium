```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which suits the Adult dataset's mix of ordinal and categorical features. With 14 fields and 256 values each, an embedding dimension of 8 yields ~32k parameters — fast to train and infer. We expect FM to exceed GBDT's 0.8664 accuracy while staying well below its 7570 Ir/item. If dev accuracy ≤ 0.8664 or Ir/item ≥ 5000, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
K_CANDIDATES = [4, 8, 16]  # embedding dimensions to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, k, rng, n_epochs):
    n, d = X.shape
    # parameters: bias, linear[d*256], emb[d*256*k]
    bias = np.float32(0.0)
    linear = np.zeros(d * 256, np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d * 256, k)) * math.sqrt(6.0 / k)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (bs, d)
            yb = y[idx]          # (bs,)
            bs = len(yb)

            # ---- forward ----
            # linear part
            lin = linear[xb.ravel()].reshape(bs, d).sum(axis=1)  # (bs,)
            # interaction part: 0.5 * ( (sum emb)^2 - sum emb^2 )
            e = emb[xb.ravel()].reshape(bs, d, k)                # (bs, d, k)
            sum_e = e.sum(axis=1)                                # (bs, k)
            sum_e2 = (e * e).sum(axis=1)                         # (bs, k)
            inter = 0.5 * ((sum_e * sum_e - sum_e2).sum(axis=1)) # (bs,)
            logits = bias + lin + inter                          # (bs,)

            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)                   # (bs,)

            # ---- backward ----
            # bias
            g_bias = grad.mean()
            # linear
            g_lin = np.zeros_like(linear)
            np.add.at(g_lin, xb.ravel(), np.repeat(grad, d) / bs)
            g_lin += L2 * linear
            # emb
            g_emb = np.zeros_like(emb)
            # dL/de_{j,v,l} = grad_i * (sum_e_{i,l} - e_{i,j,v,l})
            # For each sample i, feature j, value v=xb[i,j], latent l:
            #   contribution = grad_i * (sum_e[i,l] - e[i,j,l])
            # We can compute by looping over features (d=14 small)
            for j in range(d):
                v = xb[:, j]                                     # (bs,)
                e_j = e[:, j, :]                                 # (bs, k)
                # grad_i * (sum_e[i,:] - e_j[i,:])  -> (bs, k)
                g = grad[:, None] * (sum_e - e_j)                # (bs, k)
                np.add.at(g_emb, (j * 256 + v)[:, None] * k + np.arange(k), g / bs)
            g_emb += L2 * emb

            # ---- Adam update ----
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            emb -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

    return bias, linear, emb


def evaluate(X, y, bias, linear, emb, k):
    n, d = X.shape
    e = emb[X.ravel()].reshape(n, d, k)
    sum_e = e.sum(axis=1)
    sum_e2 = (e * e).sum(axis=1)
    inter = 0.5 * ((sum_e * sum_e - sum_e2).sum(axis=1))
    lin = linear[X.ravel()].reshape(n, d).sum(axis=1)
    logits = bias + lin + inter
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]

    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, split)))

    best_acc, best_k = -1, K_CANDIDATES[0]
    for k in K_CANDIDATES:
        rng_k = np.random.default_rng(SEED + k)
        bias, linear, emb = train_fm(X_tr, y_tr, k, rng_k, n_epochs)
        acc = evaluate(X_va, y_va, bias, linear, emb, k)
        if acc > best_acc:
            best_acc, best_k = acc, k
            best_params = (bias, linear, emb)

    # retrain on full data with best_k
    rng_full = np.random.default_rng(SEED + best_k * 100)
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, n)))
    bias, linear, emb = train_fm(X, y, best_k, rng_full, n_epochs_full)

    # write weights.bin
    magic = 0x464D5F31  # "FM_1"
    C = card["classes"]
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = calloc(k, sizeof(float));
    float *sum_e2 = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float logit = *bias;
        // linear part
        for (int j = 0; j < d; j++) logit += linear[j * 256 + xi[j]];
        // interaction part
        memset(sum_e, 0, k * sizeof(float));
        memset(sum_e2, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * k;
            for (int l = 0; l < k; l++) {
                float v = e[l];
                sum_e[l] += v;
                sum_e2[l] += v * v;
            }
        }
        for (int l = 0; l < k; l++) logit += 0.5f * (sum_e[l] * sum_e[l] - sum_e2[l]);

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_e); free(sum_e2);
    return 0;
}
```