```hypothesis
A two-hidden-layer MLP (256 units each) with per-position character embeddings for the first layer
captures high-order sequential patterns in the 16-byte context better than fixed-order n-grams.
If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline), the hypothesis fails.
```

```python
"""Two-hidden-layer MLP with per-position embeddings for 16-byte character context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, os, struct, sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

H1, H2 = 256, 256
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
    d = card["input"]["bytes"]            # 16
    C = card["classes"]                   # 65
    class_chars = card["class_chars"]     # list of 65 single-char strings

    # map byte value -> class index (0..64)
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([byte_to_class[r[0]] for r in records(sys.argv[3])], dtype=np.int64)

    # convert input bytes to class indices
    X = byte_to_class[X_raw]              # (n, 16) int32

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    scale = math.sqrt(6.0 / 65)
    E = rng.uniform(-scale, scale, (d, 65, H1)).astype(np.float32)   # (16,65,H1)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.uniform(-math.sqrt(6.0/H1), math.sqrt(6.0/H1), (H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.uniform(-math.sqrt(6.0/H2), math.sqrt(6.0/H2), (H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                    # (b, 16)
            yb = y[idx]                    # (b,)

            # forward
            h1 = b1 + np.sum(E[np.arange(d), xb.T], axis=0).T   # (b, H1)
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2                            # (b, H2)
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3                        # (b, C)

            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)   # (b, C)

            # backward
            db3 = grad_out.sum(axis=0)
            dW3 = h2_relu.T @ grad_out + L2 * W3
            dh2_relu = grad_out @ W3.T
            dh2 = dh2_relu * (h2 > 0)
            db2 = dh2.sum(axis=0)
            dW2 = h1_relu.T @ dh2 + L2 * W2
            dh1_relu = dh2 @ W2.T
            dh1 = dh1_relu * (h1 > 0)
            db1 = dh1.sum(axis=0)

            dE = np.zeros_like(E)
            for j in range(d):
                np.add.at(dE[j], xb[:, j], dh1)
            dE += L2 * E

            grads = [dE, db1, dW2, db2, dW3, db3]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # expand embeddings to full 256-byte tables for fast inference
    T1 = np.zeros((d, 256, H1), dtype=np.float32)
    for j in range(d):
        for c in range(65):
            bval = ord(class_chars[c])
            T1[j, bval] = E[j, c]

    # write weights.bin
    # magic 0x4D4C5032 ('2PLM' little-endian), d, H1, H2, C
    header = struct.pack("<5i", 0x4D4C5032, d, H1, H2, C)
    body = (
        T1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 16 || C != 65 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // layer 1: embedding sum + bias
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // layer 2: dense + bias
        for (int v = 0; v < H2; v++) h2[v] = b2[v];
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // output layer
        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```