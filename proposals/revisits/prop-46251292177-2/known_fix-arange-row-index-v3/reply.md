```hypothesis
Family: label-embed (factorized linear model with per-position byte embeddings).
Why: The task predicts the next character from 16 context bytes. A linear model on one-hot bytes (label-linear) has 16*256*65 ≈ 266k parameters but cannot share statistical strength across similar bytes. By learning a low-dimensional embedding (D=16) for each byte at each position, we reduce parameters to ~82k while allowing the model to generalize across related characters (e.g., letters, digits). This should improve accuracy over label-linear (0.3375) at similar or lower inference cost.
Failure: If dev accuracy ≤ 0.3375 or inference cost exceeds label-linear significantly, the hypothesis is disproved.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 16            # embedding dimension
LR = 0.01
BATCH = 256
EPOCHS = 20
SEED = 1
L2 = 1e-4
MAGIC = 0x454D4244  # "EMBD"

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]

    X_recs = read_records(sys.argv[2])
    y_recs = read_records(sys.argv[3])
    n = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    embed = rng.normal(0, 0.01, size=(d, 256, D)).astype(np.float32)
    W = rng.normal(0, 0.01, size=(d, D, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    # Adam state
    m_embed, v_embed = np.zeros_like(embed), np.zeros_like(embed)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    idxs = np.arange(n)
    for _ in range(EPOCHS):
        rng.shuffle(idxs)
        for s in range(0, n, BATCH):
            batch_idx = idxs[s:s+BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            bsz = len(batch_idx)

            # Forward: (bsz, d, D)
            emb = embed[np.arange(d), xb.T].transpose(1, 0, 2)
            flat = emb.reshape(bsz, d*D)
            logits = flat @ W.reshape(d*D, C) + bias

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz

            # Gradients
            grad_bias = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ W.reshape(d*D, C).T
            grad_emb = grad_flat.reshape(bsz, d, D)

            grad_embed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j, :])
            grad_W = flat.T @ grad_logits
            grad_W = grad_W.reshape(d, D, C)

            # L2
            grad_embed += L2 * embed
            grad_W += L2 * W
            grad_bias += L2 * bias

            # Adam update
            t += 1
            for param, grad, m, v in [
                (embed, grad_embed, m_embed, v_embed),
                (W, grad_W, m_W, v_W),
                (bias, grad_bias, m_bias, v_bias),
            ]:
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * (grad * grad)
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    header = struct.pack("<4i", MAGIC, d, D, C)
    out = header + embed.astype("<f4").tobytes() + W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected_floats = (long)d * 256 * D + (long)d * D * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 4);
    const float *W = embed + (long)d * 256 * D;
    const float *bias = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            const float *e = embed + ((long)j * 256 + b) * D;
            const float *Wj = W + (long)j * D * C;
            for (int kk = 0; kk < D; kk++) {
                float ek = e[kk];
                if (ek == 0.0f) continue;
                for (int c = 0; c < C; c++) {
                    scores[c] += ek * Wj[(long)kk * C + c];
                }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```