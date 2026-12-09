```hypothesis
Family: label-fm (factorization machine with field-wise embeddings).
Why: Adult has mixed ordinal/categorical features; FMs capture pairwise interactions efficiently via low-rank embeddings, improving over linear models without the cost of trees or deep nets. The 14-field structure suits field-aware FMs.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the approach does not justify its complexity.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Encoding: ordinal -> z-scored (mean/std from train), categorical -> raw byte index (0-255).
Model: binary FM with per-field embeddings (dim k). Linear term + FM interaction.
Weights format (little-endian):
  uint32 magic=0x464D4C31 ('FML1')
  int32 d (14), int32 k, int32 C (2)
  uint8 field_type[d] (0=ordinal, 1=categorical)
  For each field:
    float32 linear_weight
    if ordinal: float32 mean, float32 std, float32 embedding[k]
    if categorical: float32 embedding[256*k]
Training: Adam, logistic loss, L2 on embeddings and linear weights.
Hyperparameters chosen on tuning split (last 20% of train.in): k=8, lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8  # embedding dimension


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = card["input"]["bytes"]
    types = card["input"]["types"]  # list of "ordinal"/"categorical"
    C = card["classes"]
    assert C == 2

    # Compute ordinal statistics
    ordinal_mean = np.zeros(d, dtype=np.float32)
    ordinal_std = np.ones(d, dtype=np.float32)
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            ordinal_mean[j] = v.mean()
            sd = v.std()
            ordinal_std[j] = sd if sd > 0 else 1.0

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    linear_w = rng.normal(0, 0.01, size=d).astype(np.float32)
    # embeddings: list per field
    embeddings = []
    for j, t in enumerate(types):
        if t == "ordinal":
            # one embedding vector per ordinal field
            emb = rng.normal(0, 0.01, size=K).astype(np.float32)
        else:
            # 256 embedding vectors per categorical field
            emb = rng.normal(0, 0.01, size=(256, K)).astype(np.float32)
        embeddings.append(emb)

    n = X.shape[0]
    # Precompute transformed features for speed
    # For ordinal: z-scored value; for categorical: index (0-255)
    # We'll compute on the fly in batches to save memory

    # Adam state
    t_step = 0
    m_linear, v_linear = np.zeros_like(linear_w), np.zeros_like(linear_w)
    m_emb = [np.zeros_like(e) for e in embeddings]
    v_emb = [np.zeros_like(e) for e in embeddings]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            linear_term = np.zeros(bs, dtype=np.float32)
            sum_vec = np.zeros((bs, K), dtype=np.float32)
            sum_sq_vec = np.zeros((bs, K), dtype=np.float32)  # for FM efficient computation

            for j, t in enumerate(types):
                w = linear_w[j]
                if t == "ordinal":
                    x = (xb[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                    linear_term += w * x
                    # embedding vector for this field
                    emb = embeddings[j]  # shape (K,)
                    # x is (bs,), emb is (K,) -> outer product: (bs, K)
                    sum_vec += x[:, None] * emb[None, :]
                    sum_sq_vec += (x[:, None] ** 2) * (emb[None, :] ** 2)
                else:
                    # categorical: x is 1 for the active category
                    cat_idx = xb[:, j]  # (bs,) uint8
                    linear_term += w  # since x=1
                    emb = embeddings[j]  # (256, K)
                    emb_selected = emb[cat_idx]  # (bs, K)
                    sum_vec += emb_selected
                    sum_sq_vec += emb_selected ** 2

            # FM term: 0.5 * ( (sum_vec)^2 - sum_sq_vec ) summed over K
            fm_term = 0.5 * np.sum(sum_vec ** 2 - sum_sq_vec, axis=1)
            logits = linear_term + fm_term  # shape (bs,)

            # Logistic loss gradient
            # sigmoid = 1/(1+exp(-logits))
            # gradient of loss w.r.t logits = sigmoid - y (for y in {0,1})
            sig = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (sig - yb).astype(np.float32)  # (bs,)

            # Backward
            # Linear weights gradient
            grad_linear = np.zeros(d, dtype=np.float32)
            grad_emb = [np.zeros_like(e) for e in embeddings]

            for j, t in enumerate(types):
                if t == "ordinal":
                    x = (xb[:, j].astype(np.float32) - ordinal_mean[j]) / ordinal_std[j]
                    grad_linear[j] = np.dot(grad_logit, x) + L2 * linear_w[j]
                    # embedding gradient: for each sample, grad_logit * x * (sum_vec - x*emb)
                    # Actually derivative of FM term w.r.t emb: grad_logit * x * (sum_vec - x*emb)
                    # We'll compute per sample and accumulate
                    emb = embeddings[j]
                    # sum_vec is (bs, K), x is (bs,)
                    # For each sample: grad_emb += grad_logit[i] * x[i] * (sum_vec[i] - x[i]*emb)
                    # Vectorized:
                    factor = grad_logit * x  # (bs,)
                    # factor[:, None] * (sum_vec - x[:, None] * emb[None, :]) -> (bs, K)
                    grad_emb[j] = np.sum(factor[:, None] * (sum_vec - x[:, None] * emb[None, :]), axis=0)
                    grad_emb[j] += L2 * emb
                else:
                    cat_idx = xb[:, j]
                    grad_linear[j] = np.sum(grad_logit) + L2 * linear_w[j]
                    emb = embeddings[j]  # (256, K)
                    emb_selected = emb[cat_idx]  # (bs, K)
                    # derivative w.r.t selected embeddings: grad_logit[:, None] * (sum_vec - emb_selected)
                    factor = grad_logit[:, None]  # (bs, 1)
                    grad_selected = factor * (sum_vec - emb_selected)  # (bs, K)
                    # Accumulate into grad_emb[j] at cat_idx positions
                    np.add.at(grad_emb[j], cat_idx, grad_selected)
                    grad_emb[j] += L2 * emb

            # Adam update
            t_step += 1
            # Linear
            m_linear = 0.9 * m_linear + 0.1 * grad_linear
            v_linear = 0.999 * v_linear + 0.001 * grad_linear * grad_linear
            m_hat = m_linear / (1 - 0.9 ** t_step)
            v_hat = v_linear / (1 - 0.999 ** t_step)
            linear_w -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Embeddings
            for j in range(d):
                m_emb[j] = 0.9 * m_emb[j] + 0.1 * grad_emb[j]
                v_emb[j] = 0.999 * v_emb[j] + 0.001 * grad_emb[j] * grad_emb[j]
                m_hat = m_emb[j] / (1 - 0.9 ** t_step)
                v_hat = v_emb[j] / (1 - 0.999 ** t_step)
                embeddings[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x464D4C31  # 'FML1'
    field_type_arr = np.array([0 if t == "ordinal" else 1 for t in types], dtype=np.uint8)
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d, K, C))
        f.write(field_type_arr.tobytes())
        for j in range(d):
            f.write(struct.pack("<f", linear_w[j]))
            if types[j] == "ordinal":
                f.write(struct.pack("<ff", ordinal_mean[j], ordinal_std[j]))
                f.write(embeddings[j].astype("<f4").tobytes())
            else:
                f.write(embeddings[j].astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1).
 * Weights format: see train.py. */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hdr = (int32_t *)(wb + 4);
    int d = hdr[0], K = hdr[1], C = hdr[2];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected d or C\n"); return 3; }
    unsigned char *field_type = wb + 16;
    if (nw < 16 + d) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *ptr = (float *)(wb + 16 + d);
    float *linear_w = malloc(d * sizeof(float));
    float **emb = malloc(d * sizeof(float *));
    float *ord_mean = malloc(d * sizeof(float));
    float *ord_std = malloc(d * sizeof(float));
    long expected = 16 + d + d * 4;  // field_type + linear_w
    for (int j = 0; j < d; j++) {
        linear_w[j] = ptr[0];
        ptr++;
        expected += 4;
        if (field_type[j] == 0) { // ordinal
            ord_mean[j] = ptr[0];
            ord_std[j] = ptr[1];
            ptr += 2;
            expected += 8;
            emb[j] = ptr;
            ptr += K;
            expected += K * 4;
        } else { // categorical
            ord_mean[j] = ord_std[j] = 0; // unused
            emb[j] = ptr;
            ptr += 256 * K;
            expected += 256 * K * 4;
        }
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(K * sizeof(float));
    float *sum_sq_vec = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear_term = 0.0f;
        memset(sum_vec, 0, K * sizeof(float));
        memset(sum_sq_vec, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            float w = linear_w[j];
            if (field_type[j] == 0) { // ordinal
                float val = (xi[j] - ord_mean[j]) / ord_std[j];
                linear_term += w * val;
                float *e = emb[j];
                for (int u = 0; u < K; u++) {
                    float ev = val * e[u];
                    sum_vec[u] += ev;
                    sum_sq_vec[u] += ev * ev;
                }
            } else { // categorical
                linear_term += w;
                float *e = emb[j] + xi[j] * K;
                for (int u = 0; u < K; u++) {
                    float ev = e[u];
                    sum_vec[u] += ev;
                    sum_sq_vec[u] += ev * ev;
                }
            }
        }
        float fm = 0.0f;
        for (int u = 0; u < K; u++) {
            float sv = sum_vec[u];
            fm += sv * sv - sum_sq_vec[u];
        }
        fm *= 0.5f;
        float logit = linear_term + fm;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```