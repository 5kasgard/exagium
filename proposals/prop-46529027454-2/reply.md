```hypothesis
Family: label-embed (position-specific embedding + linear output). Factorizes the linear model's 4096×65 weight matrix into a 4096×D embedding table and a D×65 output matrix (D=32). Captures character similarities (e.g., 'a'≈'b') that one-hot linear cannot, while adding only ~500k multiply-adds per item (vs label-linear's ~1k adds). Should beat label-linear's 33.75% dev accuracy. If dev accuracy ≤34%, the low-rank factorization is insufficient for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 32
SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 256
EPOCHS = 25

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    N = X.shape[0]
    # Flatten (position, byte) to index in [0, d*256)
    indices = X.astype(np.int32) + (np.arange(d) * 256).reshape(1, -1)

    rng = np.random.default_rng(SEED)
    # Embedding table: (d*256, D)
    E = rng.normal(0, 0.01, (d * 256, D)).astype(np.float32)
    W_out = rng.normal(0, 0.01, (D, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mW, vW = np.zeros_like(W_out), np.zeros_like(W_out)
    mb, vb = np.zeros_like(b), np.zeros_like(b)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            ind = indices[idx]          # (B, d)
            yy = y[idx]
            B = len(yy)

            # Forward: sum embeddings for each position
            emb_sum = np.zeros((B, D), np.float32)
            for j in range(d):
                emb_sum += E[ind[:, j]]

            logits = emb_sum @ W_out + b  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B  # (B, C)

            # Gradients
            grad_W = emb_sum.T @ grad_logits + L2 * W_out
            grad_b = grad_logits.sum(axis=0)
            grad_emb_sum = grad_logits @ W_out.T  # (B, D)

            grad_E = np.zeros_like(E)
            for j in range(d):
                np.add.at(grad_E, ind[:, j], grad_emb_sum)
            grad_E += L2 * E

            # Adam update
            t += 1
            # E
            mE = beta1 * mE + (1 - beta1) * grad_E
            vE = beta2 * vE + (1 - beta2) * grad_E * grad_E
            mE_hat = mE / (1 - beta1 ** t)
            vE_hat = vE / (1 - beta2 ** t)
            E -= LR * mE_hat / (np.sqrt(vE_hat) + eps)
            # W_out
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W_out -= LR * mW_hat / (np.sqrt(vW_hat) + eps)
            # b
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # Export: magic, d, D, C, E[d*256*D], W_out[D*C], b[C]
    magic = 0x44424D45  # "EMBD" little-endian
    out = struct.pack("<4i", magic, d, D, C)
    out += E.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x44424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W_out = E + (long)d * 256 * D;
    const float *b = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(emb_sum, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) emb_sum[u] += e[u];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int u = 0; u < D; u++) sum += emb_sum[u] * W_out[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```