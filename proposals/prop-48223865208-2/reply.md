```hypothesis
We propose a factorization machine (FM) with shared embeddings across classes and class-specific linear weights.
FM captures pairwise feature interactions efficiently via the FM trick (O(d·K) per item), which is known to excel on tabular data like Adult.
The embedding dimension K=8 keeps inference fast while improving over linear models.
If dev accuracy does not exceed label-linear (0.8524), the hypothesis fails.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D3130, d, K, C; float32 biases[C], linear[C][d][256], emb[d][256][K]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on the tuning split: last 20% of train.in)
K = 8                 # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: biases (C), linear (C, d, 256), emb (d, 256, K)
    biases = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_biases, v_biases = np.zeros_like(biases), np.zeros_like(biases)
    m_linear, v_linear = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward pass
            # S = sum_j emb[j, xb[:, j]]  -> (B, K)
            S = np.zeros((B, K), np.float32)
            Sq = np.zeros((B, K), np.float32)
            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                v = xb[:, j]
                S += emb[j, v]
                Sq += emb[j, v] ** 2
                for c in range(C):
                    lin[:, c] += linear[c, j, v]

            interaction = 0.5 * np.sum(S * S - Sq, axis=1)  # (B,)
            logits = biases + lin + interaction[:, None]    # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # gradient w.r.t. logits

            # Gradients
            g_biases = np.sum(probs, axis=0)
            g_linear = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            for j in range(d):
                v = xb[:, j]
                for c in range(C):
                    g_linear[c, j, v] += np.sum(probs[:, c])
                # embedding gradient: probs[:, c] * (S[:, k] - emb[j, v, k]) summed over c? Wait, interaction is shared.
                # d(interaction)/d(emb[j,v,k]) = S[:,k] - emb[j,v,k]
                # So for each sample, the gradient for emb[j,v] is (sum_c probs[:,c]) * (S - emb[j,v])
                # Because interaction is added to all classes equally.
                # Let's compute sum_probs = np.sum(probs, axis=1)  (B,)
                # Then for each k: g_emb[j, v, k] += sum_probs * (S[:,k] - emb[j, v, k])
                sum_probs = np.sum(probs, axis=1)
                for k in range(K):
                    g_emb[j, v, k] += np.dot(sum_probs, S[:, k] - emb[j, v, k])

            # Add L2 regularization
            g_biases += L2 * biases
            g_linear += L2 * linear
            g_emb += L2 * emb

            # Adam update
            t += 1
            # biases
            m_biases = beta1 * m_biases + (1 - beta1) * g_biases
            v_biases = beta2 * v_biases + (1 - beta2) * g_biases * g_biases
            m_hat = m_biases / (1 - beta1 ** t)
            v_hat = v_biases / (1 - beta2 ** t)
            biases -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_linear = beta1 * m_linear + (1 - beta1) * g_linear
            v_linear = beta2 * v_linear + (1 - beta2) * g_linear * g_linear
            m_hat = m_linear / (1 - beta1 ** t)
            v_hat = v_linear / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x464D3130  # "FM10"
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += biases.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16
        + (size_t)C * 4
        + (size_t)C * d * 256 * 4
        + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *biases = p; p += C;
    const float *linear = p; p += (size_t)C * d * 256;
    const float *emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = (float *)malloc(sizeof(float) * K);
    float *Sq = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {biases[0], biases[1]};
        memset(S, 0, sizeof(float) * K);
        memset(Sq, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            size_t lin_off = (size_t)j * 256 + v;
            score[0] += linear[lin_off];
            score[1] += linear[(size_t)d * 256 + lin_off];

            const float *e = emb + ((size_t)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = e[kk];
                S[kk] += val;
                Sq[kk] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += S[kk] * S[kk] - Sq[kk];
        }
        interaction *= 0.5f;
        score[0] += interaction;
        score[1] += interaction;

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(S); free(Sq);
    if (x) free(x);
    return 0;
}
```