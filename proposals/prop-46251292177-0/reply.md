```hypothesis
Factorization Machine (FM) with rank-4 pairwise interactions. The Adult dataset has strong feature crosses (e.g., education × occupation, marital-status × relationship) that a linear model misses. A low-rank FM captures these with O(d*k) extra parameters and inference cost. If it fails to beat label-linear, pairwise interactions are insufficient or rank 4 is too small.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters
K = 4                 # latent dimension for pairwise interactions
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x464D3131   # "FM11"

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
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # --- compute normalization for ordinal features ---
    ordinal_mu = np.zeros(d, dtype=np.float64)
    ordinal_sd = np.ones(d, dtype=np.float64)
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            ordinal_mu[j] = v.mean()
            ordinal_sd[j] = v.std() or 1.0

    # --- parameter initialization ---
    # linear weights: for each feature j, if ordinal -> (C,), else -> (256, C)
    # embeddings: for each feature j, if ordinal -> (C, K), else -> (256, C, K)
    linear_w = []
    emb = []
    for j, t in enumerate(types):
        if t == "ordinal":
            linear_w.append(rng.normal(0, 0.01, size=(C,)).astype(np.float32))
            emb.append(rng.normal(0, 0.01, size=(C, K)).astype(np.float32))
        else:
            linear_w.append(rng.normal(0, 0.01, size=(256, C)).astype(np.float32))
            emb.append(rng.normal(0, 0.01, size=(256, C, K)).astype(np.float32))

    params = linear_w + emb
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward_batch(Xb):
        """Compute logits for a batch Xb (m, d). Returns logits (m, C), emb_sum (m, C, K), emb_sq_sum (m, C)"""
        m = Xb.shape[0]
        logits = np.zeros((m, C), dtype=np.float32)
        emb_sum = np.zeros((m, C, K), dtype=np.float32)
        emb_sq_sum = np.zeros((m, C), dtype=np.float32)
        for j, t in enumerate(types):
            vals = Xb[:, j]
            if t == "ordinal":
                norm = (vals.astype(np.float32) - ordinal_mu[j]) / ordinal_sd[j]  # (m,)
                # linear
                logits += norm[:, None] * linear_w[j]  # (m, C)
                # embedding
                e = norm[:, None, None] * emb[j]       # (m, C, K)
                emb_sum += e
                emb_sq_sum += (e * e).sum(axis=2)
            else:
                # categorical: gather
                logits += linear_w[j][vals]            # (m, C)
                e = emb[j][vals]                       # (m, C, K)
                emb_sum += e
                emb_sq_sum += (e * e).sum(axis=2)
        # interaction term: 0.5 * (|sum|^2 - sum|e|^2)
        interaction = 0.5 * ((emb_sum * emb_sum).sum(axis=2) - emb_sq_sum)  # (m, C)
        logits += interaction
        return logits

    def softmax_cross_entropy(logits, yb):
        m = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(m), yb] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(m), yb] -= 1.0
        grad /= m
        return loss, grad.astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            # forward
            m = Xb.shape[0]
            logits = np.zeros((m, C), dtype=np.float32)
            emb_sum = np.zeros((m, C, K), dtype=np.float32)
            emb_sq_sum = np.zeros((m, C), dtype=np.float32)
            # we also need to store per-feature embeddings for backward
            e_per_feature = []  # list of (m, C, K)
            for j, t_ in enumerate(types):
                vals = Xb[:, j]
                if t_ == "ordinal":
                    norm = (vals.astype(np.float32) - ordinal_mu[j]) / ordinal_sd[j]
                    logits += norm[:, None] * linear_w[j]
                    e = norm[:, None, None] * emb[j]
                    emb_sum += e
                    emb_sq_sum += (e * e).sum(axis=2)
                    e_per_feature.append(e)
                else:
                    logits += linear_w[j][vals]
                    e = emb[j][vals]
                    emb_sum += e
                    emb_sq_sum += (e * e).sum(axis=2)
                    e_per_feature.append(e)
            interaction = 0.5 * ((emb_sum * emb_sum).sum(axis=2) - emb_sq_sum)
            logits += interaction

            # loss and gradient on logits
            _, grad_logits = softmax_cross_entropy(logits, yb)  # (m, C)

            # gradients
            grad_linear = [np.zeros_like(w) for w in linear_w]
            grad_emb = [np.zeros_like(e) for e in emb]

            # gradient of interaction term w.r.t. emb_sum
            # interaction_c = 0.5 * (sum_k emb_sum_{c,k}^2 - sum_i e_{i,c,k}^2)
            # d interaction_c / d emb_sum_{c,k} = emb_sum_{c,k}
            grad_emb_sum = grad_logits[:, :, None] * emb_sum  # (m, C, K)

            # gradient w.r.t. each feature's embedding
            for j, t_ in enumerate(types):
                vals = Xb[:, j]
                e = e_per_feature[j]  # (m, C, K)
                # grad from emb_sum part
                g = grad_emb_sum  # (m, C, K)
                # grad from -0.5 * sum_i |e_i|^2 part: -e_i
                g = g - 0.5 * grad_logits[:, :, None] * e
                if t_ == "ordinal":
                    norm = (vals.astype(np.float32) - ordinal_mu[j]) / ordinal_sd[j]
                    # linear gradient
                    grad_linear[j] += (grad_logits.T @ norm).astype(np.float32)  # (C,)
                    # embedding gradient: g * norm[:, None, None]
                    g = g * norm[:, None, None]
                    # accumulate over batch
                    grad_emb[j] += g.sum(axis=0)  # (C, K)
                else:
                    # linear gradient: scatter add
                    np.add.at(grad_linear[j], vals, grad_logits)
                    # embedding gradient: scatter add
                    np.add.at(grad_emb[j], vals, g)

            # add L2 regularization
            for j in range(d):
                grad_linear[j] += L2 * linear_w[j]
                grad_emb[j] += L2 * emb[j]

            # Adam update
            t += 1
            grads = grad_linear + grad_emb
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- build lookup tables for inference ---
    # For each feature j, for each value v in 0..255, we store:
    #   linear: C floats
    #   embedding: C*K floats
    #   squared norm of embedding per class: C floats
    # Total per value: C*(K+2) floats
    per_val = C * (K + 2)
    table = np.zeros((d, 256, per_val), dtype=np.float32)
    for j, t_ in enumerate(types):
        if t_ == "ordinal":
            for v in range(256):
                norm = (v - ordinal_mu[j]) / ordinal_sd[j]
                lin = norm * linear_w[j]  # (C,)
                e = norm * emb[j]         # (C, K)
                sq = (e * e).sum(axis=1)  # (C,)
                table[j, v, :C] = lin
                table[j, v, C:C+C*K] = e.ravel()
                table[j, v, C+C*K:] = sq
        else:
            for v in range(256):
                lin = linear_w[j][v]
                e = emb[j][v]
                sq = (e * e).sum(axis=1)
                table[j, v, :C] = lin
                table[j, v, C:C+C*K] = e.ravel()
                table[j, v, C+C*K:] = sq

    # flatten to 1D array: feature-major, then value-major
    flat = table.ravel()

    # write weights.bin
    header = struct.pack("<4I", MAGIC, d, C, K)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(flat.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }
    int per_val = C * (K + 2);
    long expected = 16 + 4L * d * 256 * per_val;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *table = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *logits = malloc(C * sizeof(float));
    float *emb_sum = malloc(C * K * sizeof(float));
    float *emb_sq_sum = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(logits, 0, C * sizeof(float));
        memset(emb_sum, 0, C * K * sizeof(float));
        memset(emb_sq_sum, 0, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *entry = table + ((long)j * 256 + xi[j]) * per_val;
            const float *lin = entry;
            const float *emb = entry + C;
            const float *sq = entry + C + C * K;
            for (int c = 0; c < C; c++) {
                logits[c] += lin[c];
                float *es = emb_sum + c * K;
                for (int kk = 0; kk < K; kk++) es[kk] += emb[c * K + kk];
                emb_sq_sum[c] += sq[c];
            }
        }
        // interaction
        for (int c = 0; c < C; c++) {
            float *es = emb_sum + c * K;
            float dot = 0.0f;
            for (int kk = 0; kk < K; kk++) dot += es[kk] * es[kk];
            logits[c] += 0.5f * (dot - emb_sq_sum[c]);
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(logits); free(emb_sum); free(emb_sq_sum);
    return 0;
}
```