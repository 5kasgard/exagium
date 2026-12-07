```hypothesis
label-fm: Factorization Machine (rank 2) on the 14 byte-features. The Adult task has strong feature interactions (e.g., education×occupation, marital×sex) that linear models miss. FM captures all pairwise interactions with O(R·d) parameters (R=2, d=14) and inference cost ~91 dot-products of dim-2 vectors per item. Expects ~0.856 dev accuracy at ~1500 Ir/item (2× linear). Fails if accuracy ≤ 0.8524 or Ir/item > 2500.
```
```python
"""label-fm: Factorization Machine (rank R) for tabular byte-features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x464D3100+R, int32 d, R, C; float32 E[d][256][R], W[d][256][C], b[C]."""
import json, math, struct, sys

import numpy as np

R = 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, y):
    """Return gradient of cross-entropy wrt logits: (P - one_hot) / n."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)
    # Embeddings E[j][v][r] and linear weights W[j][v][c], bias b[c]
    E = (rng.normal(0, 0.01, (d, 256, R))).astype(np.float32)
    W = np.zeros((d, 256, C), np.float32)
    b = np.zeros(C, np.float32)

    params = [E, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute pairwise indices for interaction term
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = X_bytes[idx], y[idx]
            bs = len(yy)

            # Linear part: sum_j W[j, xb_j, :]
            lin = b + np.sum(W[np.arange(d)[:, None], xb.T, :], axis=0)  # (bs, C)

            # FM interaction part: sum_{j<k} <E[j, xb_j], E[k, xb_k]>
            # Compute all embeddings for this batch: (d, bs, R)
            emb = E[np.arange(d)[:, None], xb.T, :]  # (d, bs, R)
            inter = np.zeros(bs, np.float32)
            for j, k in pairs:
                inter += np.sum(emb[j] * emb[k], axis=1)  # (bs,)

            logits = lin + inter[:, None]  # (bs, C)
            grad = softmax_grad(logits, yy)  # (bs, C)

            # Gradients
            # dL/db = sum_i grad_i
            g_b = grad.sum(axis=0)

            # dL/dW[j, v, c] = sum_{i: xb_i[j]=v} grad_i[c]
            g_W = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(g_W[j, :, c], vals, grad[:, c])

            # dL/dE[j, v, r] = sum_{k!=j} sum_{i: xb_i[j]=v} grad_i * E[k, xb_i[k], r]  (for shared interaction)
            # Since interaction is shared across classes, grad_i is summed over classes? No, logits_c = lin_c + inter.
            # d(logits_c)/dE = d(inter)/dE (same for all c). So dL/dE = sum_c grad_c * d(inter)/dE = (sum_c grad_c) * d(inter)/dE.
            # But wait: softmax_grad already sums over classes in the sense that it's dL/dlogits_c.
            # L = sum_c L_c. dL/dE = sum_c (dL/dlogits_c) * (dlogits_c/dE) = sum_c grad_c * d(inter)/dE.
            # d(inter)/dE[j,v] = sum_{k!=j} E[k, xb_k] * 1_{xb_j=v}.
            # So we need g_sum = grad.sum(axis=1)  (bs,)
            g_sum = grad.sum(axis=1)  # (bs,)
            g_E = np.zeros_like(E)
            for j in range(d):
                vals_j = xb[:, j]
                # Sum over k != j
                for k in range(d):
                    if k == j:
                        continue
                    # For each sample i: g_sum[i] * E[k, xb_i[k]]
                    # Accumulate into g_E[j, vals_j[i]]
                    ek = E[k, xb[:, k], :]  # (bs, R)
                    for r in range(R):
                        np.add.at(g_E[j, :, r], vals_j, g_sum * ek[:, r])

            grads = [g_E, g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2 on W only (not E, not b)
                if i == 1:
                    p -= LR * L2 * p

    # Pack weights
    magic = 0x464D3100 + R  # "FM1" + rank
    header = struct.pack("<4i", magic, d, R, C)
    out = header + E.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm: Factorization Machine inference. ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = hd[0];
    int R = magic - 0x464D3100;
    if (R < 1 || R > 8) { fprintf(stderr, "bad rank\n"); return 3; }
    int d = hd[1], C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * R + (long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * R;
    const float *b = W + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *emb = malloc(sizeof(float) * d * R);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Load embeddings for this record
        for (int j = 0; j < d; j++) {
            const float *src = E + ((long)j * 256 + xi[j]) * R;
            memcpy(emb + j * R, src, R * sizeof(float));
        }

        // Linear part
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) score[c] += w[c];
        }

        // FM interaction part (shared across classes)
        float inter = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *ej = emb + j * R;
            for (int k = j + 1; k < d; k++) {
                const float *ek = emb + k * R;
                float dot = 0.0f;
                for (int r = 0; r < R; r++) dot += ej[r] * ek[r];
                inter += dot;
            }
        }
        for (int c = 0; c < C; c++) score[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```