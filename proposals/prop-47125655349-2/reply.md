```hypothesis
Family: label-fm (Factorization Machine with class-specific embeddings).
Why: Adult data has categorical features with interactions; FM captures pairwise interactions efficiently via embeddings (K=4), adding only ~3x parameters over linear. Inference cost stays low (O(d*K*C)) while modeling feature combinations.
Failure: If dev accuracy <= label-linear (0.8524) or instructions/item > 2000, the model is not an improvement.
```

```python
"""Factorization Machine with class-specific embeddings for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each column j (0..d-1) has a linear weight table L_j[256][C] and an embedding table E_j[256][C][K].
Logits[c] = sum_j L_j[x_j][c] + 0.5 * sum_k ( (sum_j E_j[x_j][c][k])^2 - sum_j E_j[x_j][c][k]^2 ).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Seed=1.
Exported as: magic 0x464D4C31, d, K, C; float32 L[d][256][C], E[d][256][C][K], bias[C]."""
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
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    L = [rng.normal(0, 0.01, (256, C)).astype(np.float32) for _ in range(d)]
    E = [rng.normal(0, 0.01, (256, C, K)).astype(np.float32) for _ in range(d)]
    bias = np.zeros(C, np.float32)

    params = [L, E, [bias]]
    state = []
    for p_list in params:
        if isinstance(p_list[0], np.ndarray):
            state.append([(np.zeros_like(p), np.zeros_like(p)) for p in p_list])
        else:
            state.append([(np.zeros_like(p_list[0]), np.zeros_like(p_list[0]))])

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward
            logits = np.tile(bias, (B, 1))
            S = np.zeros((B, C, K), np.float32)
            Q = np.zeros((B, C, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                logits += L[j][v]
                e = E[j][v]                 # (B, C, K)
                S += e
                Q += e * e
            I = 0.5 * np.sum(S * S - Q, axis=2)
            logits += I

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B

            # Gradients
            dbias = dlogits.sum(axis=0)
            grad_L = [np.zeros_like(L[j]) for j in range(d)]
            grad_E = [np.zeros_like(E[j]) for j in range(d)]

            for j in range(d):
                v = xb[:, j]
                # Linear gradient
                np.add.at(grad_L[j], v, dlogits)
                # Embedding gradient
                e = E[j][v]
                dE = dlogits[:, :, np.newaxis] * (S - e)
                for k in range(K):
                    np.add.at(grad_E[j][:, :, k], v, dE[:, :, k])

            # L2 regularization
            for j in range(d):
                grad_L[j] += L2 * L[j]
                grad_E[j] += L2 * E[j]

            t += 1
            # Adam update
            for j in range(d):
                for p, g, (m, v) in zip([L[j], E[j]], [grad_L[j], grad_E[j]], zip(state[0][j], state[1][j])):
                    m *= 0.9; m += 0.1 * g
                    v *= 0.999; v += 0.001 * g * g
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # bias update
            m_b, v_b = state[2][0]
            m_b *= 0.9; m_b += 0.1 * dbias
            v_b *= 0.999; v_b += 0.001 * dbias * dbias
            bias -= LR * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    for j in range(d):
        out += L[j].astype("<f4").tobytes()
    for j in range(d):
        out += E[j].astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *E = L + (long)d * 256 * C;
    const float *bias = E + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * C * K);
    float *Q = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];
        memset(S, 0, sizeof(float) * C * K);
        memset(Q, 0, sizeof(float) * C * K);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Lj = L + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) logits[c] += Lj[c];

            const float *Ej = E + ((long)j * 256 + v) * C * K;
            for (int c = 0; c < C; c++) {
                for (int kk = 0; kk < K; kk++) {
                    float e = Ej[(long)c * K + kk];
                    S[(long)c * K + kk] += e;
                    Q[(long)c * K + kk] += e * e;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = S[(long)c * K + kk];
                sum += 0.5f * (s * s - Q[(long)c * K + kk]);
            }
            logits[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```