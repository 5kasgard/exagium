```hypothesis
Family: label-gam (Generalized Additive Model with per-feature lookup tables).
Why: Optdigits pixels (0..16) have non-monotonic class-conditional distributions; a per-pixel 17-bin lookup table per class captures arbitrary univariate nonlinearities without interactions. This adds only 64*17*10=10880 params vs linear's 640, keeping inference at ~640 adds/item (comparable to label-linear's 5k Ir/item) while modeling pixel-intensity effects that linear z-scoring cannot.
Failure signal: dev accuracy ≤ 0.962 (fails to beat label-linear's 0.9613).
```
```python
"""label-gam: Generalized Additive Model with per-feature lookup tables for ordinal bytes.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Each input byte (0..16) gets a learned weight per class via a lookup table. Score_c = bias_c + sum_j table[j][x_j][c].
Adam lr=3e-3, L2=1e-4, minibatch=64, epochs=min(100, ceil(600000/n)). Exports: magic 0x47414D31, d, V, C; float32 table[d][V][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x47414D31  # 'GAM1'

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
    d = X.shape[1]
    C = card["classes"]
    V = 17  # pixel values 0..16 per card description
    assert np.max(X) < V, f"pixel value {np.max(X)} >= {V}"

    rng = np.random.default_rng(SEED)
    # table[d, V, C], small init
    table = (rng.normal(0, 0.01, (d, V, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # Adam state
    m_table, v_table = np.zeros_like(table), np.zeros_like(table)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: scores [bsz, C]
            scores = bias.copy()
            # vectorized gather: for each feature j, add table[j, xb[:,j], :]
            for j in range(d):
                scores += table[j, xb[:, j], :]

            # softmax + cross-entropy grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores, dtype=np.float32)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # dL/dscores

            # gradients
            grad_table = np.zeros_like(table)
            for j in range(d):
                # accumulate: xb[:,j] is (bsz,) indices; probs is (bsz, C)
                # grad_table[j, v, c] += sum_{i: xb[i,j]==v} probs[i, c]
                np.add.at(grad_table[j], xb[:, j], probs)
            grad_table += L2 * table
            grad_bias = probs.sum(axis=0) + L2 * bias

            t += 1
            # Adam update
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            m_table = beta1 * m_table + (1 - beta1) * grad_table
            v_table = beta2 * v_table + (1 - beta2) * grad_table * grad_table
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * grad_bias * grad_bias
            m_table_hat = m_table / (1 - beta1 ** t)
            v_table_hat = v_table / (1 - beta2 ** t)
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            table -= LR * m_table_hat / (np.sqrt(v_table_hat) + eps)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

    # export: magic, d, V, C; table[d][V][C] flat; bias[C]
    out = struct.pack("<4i", MAGIC, d, V, C)
    out += table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-gam inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (0..16). Output: one byte class index (argmax).
 * Weights format: int32 magic=0x47414D31, d, V, C; float32 table[d][V][C], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], C = hd[3];
    if (d <= 0 || V <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * V * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *table = (const float *)(hd + 4);
    const float *bias = table + (long)d * V * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    if (!scores) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= V) { fprintf(stderr, "item %ld feature %d value %u >= V=%d\n", i, j, v, V); return 3; }
            const float *row = table + ((long)j * V + v) * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```