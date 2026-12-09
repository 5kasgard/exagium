```hypothesis
We propose label-emb, an embedding-based linear model. Each of the 14 byte features is mapped to a dense vector (dimension 4), concatenated, and fed to a linear classifier. This captures per-feature non-linearities and reduces dimensionality compared to one-hot encoding, potentially improving accuracy over label-linear (0.8524) while maintaining very low inference cost. If dev accuracy does not exceed label-linear or inference cost is significantly higher, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters
D = 4
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 64
EPOCHS = 50
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: (d, 256, D)
    emb = rng.normal(0, 1.0/math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    # Linear weights: (d*D, C)
    W = rng.normal(0, 1.0/math.sqrt(d*D), size=(d*D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam states
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)

    t = 0
    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            Xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Gather embeddings: (B, d, D)
            emb_b = emb[:, Xb.T, :].transpose(1, 0, 2)
            emb_flat = emb_b.reshape(B, d*D)

            # Forward
            logits = emb_flat @ W + b
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Gradients
            grad_W = emb_flat.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_emb_flat = grad_logits @ W.T
            grad_emb_b = grad_emb_flat.reshape(B, d, D)

            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], Xb[:, j], grad_emb_b[:, j, :])

            # Adam update
            t += 1
            m_emb = BETA1 * m_emb + (1 - BETA1) * grad_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * (grad_emb * grad_emb)
            m_emb_hat = m_emb / (1 - BETA1 ** t)
            v_emb_hat = v_emb / (1 - BETA2 ** t)
            emb -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + EPS)

            m_W = BETA1 * m_W + (1 - BETA1) * grad_W
            v_W = BETA2 * v_W + (1 - BETA2) * (grad_W * grad_W)
            m_W_hat = m_W / (1 - BETA1 ** t)
            v_W_hat = v_W / (1 - BETA2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + EPS)

            m_b = BETA1 * m_b + (1 - BETA1) * grad_b
            v_b = BETA2 * v_b + (1 - BETA2) * (grad_b * grad_b)
            m_b_hat = m_b / (1 - BETA1 ** t)
            v_b_hat = v_b / (1 - BETA2 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + EPS)

    # Compute per-feature contribution tables
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        Wj = W[j*D:(j+1)*D, :]
        T[j] = emb[j] @ Wj

    # Write weights.bin
    magic = 0x454D4231  # EMB1
    header = struct.pack("<4i", magic, d, D, C)
    T_bytes = T.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(T_bytes)
        f.write(b_bytes)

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
    if (nw < 16 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *bias = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```