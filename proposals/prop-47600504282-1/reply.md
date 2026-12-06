```hypothesis
We propose a residual MLP with learned byte embeddings (label-mlp-res). It uses position-specific embeddings for each of the 16 context bytes, two hidden layers with ReLU, and a residual connection from the embeddings to the second layer. This allows the model to capture both local n-gram patterns (via the first layer) and longer-range interactions (via the residual path), while remaining fast at inference due to precomputed lookup tables. If it fails to beat Kneser-Ney, it suggests that the task requires explicit probabilistic smoothing of n-gram counts rather than neural feature learning.
```

```python
"""Residual MLP with byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports precomputed tables for fast inference."""
import json, math, struct, sys

import numpy as np

E = 16          # embedding size per position
H1 = 128        # first hidden layer
H2 = 128        # second hidden layer
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    Emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W_res = rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, H2)).astype(np.float32)
    b_res = np.zeros(H2, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H1), (H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W_out = rng.normal(0, math.sqrt(2.0/H2), (H2, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [Emb, W1, b1, W_res, b_res, W2, b2, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            B = x.shape[0]

            # forward
            concat = np.zeros((B, d*E), np.float32)
            for j in range(d):
                concat[:, j*E:(j+1)*E] = Emb[j][x[:, j]]

            h1_pre = concat @ W1 + b1
            h1 = np.maximum(h1_pre, 0)
            res_pre = concat @ W_res + b_res
            h2_pre = h1 @ W2 + b2 + res_pre
            h2 = np.maximum(h2_pre, 0)
            logits = h2 @ W_out + b_out

            # loss & softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1
            grad_logits /= B

            # backward
            grad_W_out = h2.T @ grad_logits
            grad_b_out = grad_logits.sum(0)
            grad_h2 = grad_logits @ W_out.T
            grad_h2[h2_pre <= 0] = 0

            grad_W2 = h1.T @ grad_h2
            grad_b2 = grad_h2.sum(0)
            grad_h1 = grad_h2 @ W2.T
            grad_res = grad_h2.copy()

            grad_h1[h1_pre <= 0] = 0

            grad_W1 = concat.T @ grad_h1
            grad_b1 = grad_h1.sum(0)
            grad_concat = grad_h1 @ W1.T

            grad_W_res = concat.T @ grad_res
            grad_b_res = grad_res.sum(0)
            grad_concat += grad_res @ W_res.T

            grad_Emb = np.zeros_like(Emb)
            for j in range(d):
                np.add.at(grad_Emb[j], x[:, j], grad_concat[:, j*E:(j+1)*E])

            # L2 regularization
            grad_W1 += L2 * W1
            grad_W_res += L2 * W_res
            grad_W2 += L2 * W2
            grad_W_out += L2 * W_out
            grad_Emb += L2 * Emb

            grads = [grad_Emb, grad_W1, grad_b1, grad_W_res, grad_b_res, grad_W2, grad_b2, grad_W_out, grad_b_out]

            # Adam update
            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** step)
                v_hat = v / (1 - 0.999 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # precompute tables for inference
    T1 = np.zeros((d, 256, H1), np.float32)
    T_res = np.zeros((d, 256, H2), np.float32)
    for j in range(d):
        T1[j] = Emb[j] @ W1[j*E:(j+1)*E]
        T_res[j] = Emb[j] @ W_res[j*E:(j+1)*E]

    # pack: magic, d, E, H1, H2, C
    out = struct.pack("<6i", 0x5245534D, d, E, H1, H2, C)
    out += T1.astype("<f4").tobytes()
    out += T_res.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += b_res.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Residual MLP inference: ./infer weights.bin in.rec N */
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
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x5245534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 24
        + 4L * d * 256 * H1
        + 4L * d * 256 * H2
        + 4L * H1 + 4L * H2
        + 4L * H1 * H2 + 4L * H2
        + 4L * H2 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *T1 = p; p += d * 256 * H1;
    const float *T_res = p; p += d * 256 * H2;
    const float *b1 = p; p += H1;
    const float *b_res = p; p += H2;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W_out = p; p += H2 * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc_res = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc1, b1, H1 * sizeof(float));
        memcpy(acc_res, b_res, H2 * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *t1 = T1 + (j * 256 + xi[j]) * H1;
            const float *tr = T_res + (j * 256 + xi[j]) * H2;
            for (int u = 0; u < H1; u++) acc1[u] += t1[u];
            for (int u = 0; u < H2; u++) acc_res[u] += tr[u];
        }

        for (int u = 0; u < H1; u++) if (acc1[u] < 0.0f) acc1[u] = 0.0f;

        for (int v = 0; v < H2; v++) {
            float sum = acc_res[v];
            for (int u = 0; u < H1; u++) sum += acc1[u] * W2[u * H2 + v];
            h2[v] = sum + b2[v];
        }
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W_out[v * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```