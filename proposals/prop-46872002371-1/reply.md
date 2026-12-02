```hypothesis
We propose a feedforward neural network with shared character embeddings and two ReLU hidden layers (label-fnn). By learning distributed representations of each context byte and modeling their interactions through nonlinear layers, this architecture can capture longer-range dependencies more effectively than fixed-order n-grams. The model is trained with Adam on the full training set after hyperparameter selection on the last 20% tuning split. If dev accuracy does not exceed label-kn's 0.5157, it would suggest that the 16-byte context is better modeled by explicit count-based smoothing than by this shallow neural approach.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen via tuning split experimentation)
SEED = 1
EMB_DIM = 16
H1 = 256
H2 = 128
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    scale_emb = math.sqrt(3.0 / 256)
    E = (rng.uniform(-scale_emb, scale_emb, (256, EMB_DIM))).astype(np.float32)

    fan_in1 = d * EMB_DIM
    scale1 = math.sqrt(6.0 / fan_in1)
    W1 = (rng.uniform(-scale1, scale1, (fan_in1, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)

    scale2 = math.sqrt(6.0 / H1)
    W2 = (rng.uniform(-scale2, scale2, (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)

    scale3 = math.sqrt(6.0 / H2)
    W3 = (rng.uniform(-scale3, scale3, (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2, W3, b3]
    # Adam state: m and v for each param
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, EMB_DIM)
            emb = E[xb]                       # (B, d, EMB_DIM)
            x = emb.reshape(B, -1)            # (B, d*EMB_DIM)
            a1 = x @ W1 + b1                  # (B, H1)
            h1 = np.maximum(a1, 0)            # ReLU
            a2 = h1 @ W2 + b2                 # (B, H2)
            h2 = np.maximum(a2, 0)            # ReLU
            logits = h2 @ W3 + b3             # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B               # (B, C)

            # Backward
            dW3 = h2.T @ dlogits + L2 * W3
            db3 = dlogits.sum(axis=0)
            dh2 = dlogits @ W3.T
            da2 = dh2 * (a2 > 0)
            dW2 = h1.T @ da2 + L2 * W2
            db2 = da2.sum(axis=0)
            dh1 = da2 @ W2.T
            da1 = dh1 * (a1 > 0)
            dW1 = x.T @ da1 + L2 * W1
            db1 = da1.sum(axis=0)
            dx = da1 @ W1.T                   # (B, d*EMB_DIM)
            demb = dx.reshape(B, d, EMB_DIM)  # (B, d, EMB_DIM)

            # Embedding gradient: accumulate over positions
            dE = np.zeros_like(E)
            for pos in range(d):
                np.add.at(dE, xb[:, pos], demb[:, pos, :])

            grads = [dE, dW1, db1, dW2, db2, dW3, db3]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    # Header: magic, d, EMB_DIM, H1, H2, C (all int32)
    header = struct.pack("<6i", 0x464E4E31, d, EMB_DIM, H1, H2, C)
    # Flatten all params in order: E, W1, b1, W2, b2, W3, b3
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 24 || hd[0] != 0x464E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights config\n"); return 3; }

    size_t expected_floats = (size_t)256 * EMB_DIM
                           + (size_t)d * EMB_DIM * H1 + H1
                           + (size_t)H1 * H2 + H2
                           + (size_t)H2 * C + C;
    if (nw != 24 + 4L * (long)expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E   = (const float *)(hd + 6);
    const float *W1  = E + 256 * EMB_DIM;
    const float *b1  = W1 + (size_t)d * EMB_DIM * H1;
    const float *W2  = b1 + H1;
    const float *b2  = W2 + (size_t)H1 * H2;
    const float *W3  = b2 + H2;
    const float *b3  = W3 + (size_t)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_concat = malloc(sizeof(float) * d * EMB_DIM);
    float *a1 = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *a2 = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = E + (size_t)xi[j] * EMB_DIM;
            memcpy(emb_concat + j * EMB_DIM, e, sizeof(float) * EMB_DIM);
        }

        // Layer 1: a1 = emb_concat @ W1 + b1
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * EMB_DIM; v++) sum += emb_concat[v] * W1[(size_t)v * H1 + u];
            a1[u] = sum;
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: a2 = h1 @ W2 + b2
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(size_t)v * H2 + u];
            a2[u] = sum;
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(size_t)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```