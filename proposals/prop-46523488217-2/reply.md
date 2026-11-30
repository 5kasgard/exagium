```hypothesis
Family: label-pnet (degree-2 polynomial network with factorized interactions).
Why: The linear model (label-linear) treats each position independently; GBDT wins by capturing interactions. This model adds a cheap pairwise interaction term via the outer product of summed position embeddings (K=8), giving non-linear capacity with only ~300k parameters. Inference cost ~30k Ir/item (5× linear) but far below GBDT. Should beat label-linear's 0.3375 dev accuracy.
Failure signal: Dev accuracy ≤ 0.3375 or instructions/item > 50k.
```

```python
"""label-pnet: degree-2 polynomial network with factorized pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position byte embeddings (K=8) summed to S; linear term per-position; quadratic term = vec(S S^T) @ W_quad.
Exported weights: magic 0x504E4554, d, K, C; float32 arrays E[d*256*K], W_lin[d*256*C], W_quad[K*K*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K = 8  # embedding/interaction dimension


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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Xavier init
    def xavier(fan_in, fan_out, shape):
        lim = math.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-lim, lim, shape).astype(np.float32)

    E = xavier(1, K, (d, 256, K))          # embeddings
    W_lin = xavier(1, C, (d, 256, C))      # linear weights
    W_quad = xavier(K * K, C, (K * K, C))  # quadratic weights
    bias = np.zeros(C, np.float32)

    params = [E, W_lin, W_quad, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute indices for gathering
    pos_idx = np.arange(d, dtype=np.int32)
    byte_idx = X.astype(np.int32)  # (n, d)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = byte_idx[idx]          # (B, d)
            yb = y[idx]                 # (B,)
            B = len(yb)

            # ---- Forward ----
            # Embeddings sum S (B, K)
            S = np.zeros((B, K), np.float32)
            for j in range(d):
                S += E[j, xb[:, j]]

            # Linear term L (B, C)
            L = bias.copy()
            for j in range(d):
                L += W_lin[j, xb[:, j]]

            # Quadratic term: Q = vec(S S^T) (B, K*K)
            Q = (S[:, :, None] * S[:, None, :]).reshape(B, K * K)
            Q_score = Q @ W_quad  # (B, C)

            scores = L + Q_score  # (B, C)

            # Softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dscores = (probs / B).astype(np.float32)  # (B, C)

            # ---- Backward ----
            # dL = dscores
            dL = dscores
            # dQ_score = dscores
            dQ_score = dscores
            # dW_quad = Q.T @ dQ_score
            dW_quad = Q.T @ dQ_score
            # dbias = dL.sum(0)
            dbias = dL.sum(axis=0)

            # dQ = dQ_score @ W_quad.T  (B, K*K)
            dQ = dQ_score @ W_quad.T
            dQ_mat = dQ.reshape(B, K, K)
            # dS = (dQ_mat + dQ_mat.transpose(0,2,1)) @ S[:,:,None] -> (B, K)
            dS = (dQ_mat + dQ_mat.transpose(0, 2, 1)) @ S[:, :, None]
            dS = dS.squeeze(-1)  # (B, K)

            # Gradients for E and W_lin (accumulate per position)
            dE = np.zeros_like(E)
            dW_lin = np.zeros_like(W_lin)
            for j in range(d):
                bytes_j = xb[:, j]
                np.add.at(dE[j], bytes_j, dS)
                np.add.at(dW_lin[j], bytes_j, dL)

            grads = [dE, dW_lin, dW_quad, dbias]

            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x504E4554  # 'PNET'
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += E.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_quad.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pnet inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: magic 0x504E4554, int32 d, K, C; float32 E[d*256*K], W_lin[d*256*C], W_quad[K*K*C], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x504E4554) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 16 || K != 8 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 +
        (long)d * 256 * K * 4 +
        (long)d * 256 * C * 4 +
        (long)K * K * C * 4 +
        (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *E = ptr; ptr += (long)d * 256 * K;
    const float *W_lin = ptr; ptr += (long)d * 256 * C;
    const float *W_quad = ptr; ptr += (long)K * K * C;
    const float *bias = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float S[8], L[65], Q[64], scores[65];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize S and L
        for (int kk = 0; kk < K; kk++) S[kk] = 0.0f;
        for (int c = 0; c < C; c++) L[c] = bias[c];

        // Accumulate embeddings and linear weights
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            const float *e = E + ((long)j * 256 + byte) * K;
            const float *wl = W_lin + ((long)j * 256 + byte) * C;
            for (int kk = 0; kk < K; kk++) S[kk] += e[kk];
            for (int c = 0; c < C; c++) L[c] += wl[c];
        }

        // Compute Q = vec(S S^T)
        for (int k1 = 0; k1 < K; k1++) {
            for (int k2 = 0; k2 < K; k2++) {
                Q[k1 * K + k2] = S[k1] * S[k2];
            }
        }

        // Q_score = Q @ W_quad
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int kk = 0; kk < K * K; kk++) sum += Q[kk] * W_quad[(long)kk * C + c];
            scores[c] = L[c] + sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```