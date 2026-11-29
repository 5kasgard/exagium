```hypothesis
Factorization Machines (FM) with small embeddings (k=4) capture pairwise feature interactions missed by linear models while staying fast (O(d·k) per item). Adult has strong interactions (e.g., education × occupation, marital-status × sex) that should lift accuracy above label-linear's 0.8524. If dev accuracy ≤ 0.855 the extra parameters are not justified.
```
```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encodes each of the 14 input bytes as a categorical field (0..255). Learns per-class:
  bias, linear weight per field-value, and embedding vector per field-value (size k=4).
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian):
  uint32 magic=0x464D3130, d, k, C
  for each class c in 0..C-1:
    float32 bias_c
    float32 linear_c[d][256]
    float32 embed_c[d][256][k]
"""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x464D3130  # "FM10"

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
    # params per class: bias, linear[d][256], embed[d][256][K]
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    embed = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward: compute scores for each class
            # linear term: (b, C)
            lin_term = np.zeros((b, C), np.float32)
            for c in range(C):
                for j in range(d):
                    lin_term[:, c] += linear[c, j, xb[:, j]]
            lin_term += bias

            # interaction term: 0.5 * ( (sum v)^2 - sum v^2 )
            inter_term = np.zeros((b, C), np.float32)
            for c in range(C):
                sum_v = np.zeros((b, K), np.float32)
                sum_v2 = np.zeros((b, K), np.float32)
                for j in range(d):
                    v = embed[c, j, xb[:, j], :]   # (b, K)
                    sum_v += v
                    sum_v2 += v * v
                inter_term[:, c] = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            scores = lin_term + inter_term          # (b, C)
            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)   # (b, C)

            # Gradient: dL/dscores = (probs - one_hot) / b
            grad_scores = probs.copy()
            grad_scores[np.arange(b), yb] -= 1.0
            grad_scores /= b

            # Backprop
            # bias grad
            g_bias = grad_scores.sum(axis=0)   # (C,)
            # linear grad
            g_lin = np.zeros_like(linear)
            for c in range(C):
                for j in range(d):
                    np.add.at(g_lin[c, j], xb[:, j], grad_scores[:, c])
            # embed grad
            g_emb = np.zeros_like(embed)
            for c in range(C):
                # sum_v for this class
                sum_v = np.zeros((b, K), np.float32)
                for j in range(d):
                    sum_v += embed[c, j, xb[:, j], :]
                for j in range(d):
                    v = embed[c, j, xb[:, j], :]   # (b, K)
                    # d inter / d v = sum_v - v
                    dv = (sum_v - v) * grad_scores[:, c, None]   # (b, K)
                    np.add.at(g_emb[c, j], xb[:, j], dv)

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9**t)) / (np.sqrt(v_bias / (1 - 0.999**t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9**t)) / (np.sqrt(v_lin / (1 - 0.999**t)) + 1e-8)
            # embed (add L2)
            g_emb += L2 * embed
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            embed -= LR * (m_emb / (1 - 0.9**t)) / (np.sqrt(v_emb / (1 - 0.999**t)) + 1e-8)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4I", MAGIC, d, K, C))
        for c in range(C):
            f.write(struct.pack("<f", bias[c]))
            f.write(linear[c].astype("<f4").tobytes())
            f.write(embed[c].astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: argmax class.
 * Weights format (little-endian):
 *   uint32 magic=0x464D3130, d, k, C
 *   for each class c:
 *     float32 bias_c
 *     float32 linear_c[d][256]
 *     float32 embed_c[d][256][k]
 */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }

    size_t per_class = 1 + (size_t)d * 256 + (size_t)d * 256 * K;
    size_t expected = 16 + (size_t)C * per_class * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            const float *bias_c = p; p += 1;
            const float *lin_c = p; p += d * 256;
            const float *emb_c = p; p += d * 256 * K;

            float score = *bias_c;
            // linear term
            for (int j = 0; j < d; j++) score += lin_c[j * 256 + xi[j]];
            // interaction term
            memset(sum_v, 0, K * sizeof(float));
            memset(sum_v2, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *v = emb_c + (j * 256 + xi[j]) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = v[kk];
                    sum_v[kk] += val;
                    sum_v2[kk] += val * val;
                }
            }
            for (int kk = 0; kk < K; kk++) score += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
            scores[c] = score;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```