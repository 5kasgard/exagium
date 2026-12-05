```hypothesis
Family: label-embed-mlp. Uses shared character embeddings (65×32) followed by 16 position-specific linear projections to a hidden ReLU layer (16×16=256 units), then a shared output layer to 65 classes. This factorizes the large position×class weight matrix, enabling parameter sharing across similar characters and positions, which should improve generalization on the small TinyShakespeare training set. The model is trained with Adam (lr=3e-3, L2=1e-4) for up to 100 epochs. If dev accuracy does not exceed 0.52 (beating label-kn's 0.5157) with similar or lower CPU cost, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters (tuned on last 20% of train.in)
D = 32          # embedding dimension
H = 16          # hidden units per position
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D424C  # "LMBE"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    # embedding: 65 x D
    E = (rng.uniform(-1, 1, (65, D)) * math.sqrt(6.0 / 65)).astype(np.float32)
    # position-specific projection: 16 x D x H
    W_pos = (rng.uniform(-1, 1, (d, D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b_pos = np.zeros((d, H), dtype=np.float32)
    # output layer: (16*H) x 65
    V = (rng.uniform(-1, 1, (d * H, C)) * math.sqrt(6.0 / (d * H))).astype(np.float32)
    c = np.zeros(C, dtype=np.float32)

    params = [E, W_pos, b_pos, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute one-hot indices for embedding lookup
    # X is (n, 16) of uint8
    # we'll use advanced indexing in the loop

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)

            # forward
            # embeddings: (B, 16, D)
            emb = E[xb]          # (B, d, D)
            # position projections: (B, 16, H)
            h = np.zeros((len(idx), d, H), dtype=np.float32)
            for j in range(d):
                h[:, j] = np.maximum(emb[:, j] @ W_pos[j] + b_pos[j], 0)
            h_flat = h.reshape(len(idx), -1)  # (B, d*H)
            logits = h_flat @ V + c           # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (B, C)

            # backward
            grad_V = h_flat.T @ grad_logits + L2 * V
            grad_c = grad_logits.sum(axis=0)
            grad_h_flat = grad_logits @ V.T                     # (B, d*H)
            grad_h = grad_h_flat.reshape(len(idx), d, H)        # (B, d, H)
            grad_h_pre = grad_h * (h > 0)                       # ReLU gradient

            grad_W_pos = np.zeros_like(W_pos)
            grad_b_pos = np.zeros_like(b_pos)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                grad_W_pos[j] = emb[:, j].T @ grad_h_pre[:, j] + L2 * W_pos[j]
                grad_b_pos[j] = grad_h_pre[:, j].sum(axis=0)
                grad_emb[:, j] = grad_h_pre[:, j] @ W_pos[j].T

            # embedding gradient: scatter-add from grad_emb
            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb.reshape(-1), grad_emb.reshape(-1, D))

            grads = [grad_E, grad_W_pos, grad_b_pos, grad_V, grad_c]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # layout: magic, d, D, H, C
    # then E (65*D), W_pos (d*D*H), b_pos (d*H), V (d*H*C), c (C)
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    blob = header
    blob += E.astype("<f4").tobytes()
    blob += W_pos.astype("<f4").tobytes()
    blob += b_pos.astype("<f4").tobytes()
    blob += V.astype("<f4").tobytes()
    blob += c.astype("<f4").tobytes()

    expected = 20 + 4 * (65*D + d*D*H + d*H + d*H*C + C)
    if len(blob) != expected:
        raise ValueError(f"weights size mismatch: {len(blob)} != {expected}")

    open(sys.argv[4], "wb").write(blob)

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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20 + 4L * (65L*D + d*D*H + d*H + d*H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 65 * D;
    const float *W_pos = p; p += d * D * H;
    const float *b_pos = p; p += d * H;
    const float *V = p; p += d * H * C;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * d * H);
    float *h_flat = malloc(sizeof(float) * d * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // clear h_flat
        for (int j = 0; j < d * H; j++) h_flat[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char ch = xi[j];
            const float *e = E + ch * D;
            const float *Wj = W_pos + j * D * H;
            const float *bj = b_pos + j * H;
            float *hj = h_flat + j * H;

            // hj = ReLU(e @ Wj + bj)
            for (int u = 0; u < H; u++) {
                float sum = bj[u];
                for (int v = 0; v < D; v++) {
                    sum += e[v] * Wj[v * H + u];
                }
                hj[u] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // logits = h_flat @ V + c
        for (int cl = 0; cl < C; cl++) {
            float sum = c[cl];
            for (int u = 0; u < d * H; u++) {
                sum += h_flat[u] * V[u * C + cl];
            }
            logits[cl] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) {
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb); free(h); free(h_flat); free(logits);
    return 0;
}
```