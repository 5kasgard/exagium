```hypothesis
The label-embed family learns a full 256-entry embedding vector per pixel position (64x256x8), sums them, applies an 8-unit ReLU layer, then a linear output. This removes label-linear's rank-1 constraint on ordinal features, capturing non-linear pixel-value effects while keeping inference at ~64*8 adds + 8*10 muls. If dev accuracy does not exceed 0.965, the extra parameters do not justify the family.
```
```python
"""label-embed: per-pixel-value embeddings summed, one ReLU layer, linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
W = 8  # hidden size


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
    d, C = X.shape[1], card["classes"]
    assert d == 64

    rng = np.random.default_rng(SEED)
    # Parameters: T[d, 256, W], b1[W], W2[W, C], b2[C]
    T = (rng.normal(0, 0.01, (d, 256, W)) * math.sqrt(6.0 / (d * 256))).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    W2 = (rng.normal(0, 0.01, (W, C)) * math.sqrt(6.0 / W)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [T, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward
            hidden = np.tile(b1, (m, 1))
            for j in range(d):
                hidden += T[j, xb[:, j], :]
            hidden = np.maximum(hidden, 0)  # ReLU
            logits = hidden @ W2 + b2

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_logits = (probs / m).astype(np.float32)

            # Backward
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(0)
            grad_hidden = (grad_logits @ W2.T) * (hidden > 0)
            grad_b1 = grad_hidden.sum(0)
            grad_T = np.zeros_like(T)
            for j in range(d):
                # accumulate grad_hidden for each value v
                for v in range(256):
                    mask = (xb[:, j] == v)
                    if mask.any():
                        grad_T[j, v] = grad_hidden[mask].sum(0)
            grad_T += L2 * T

            grads = [grad_T, grad_b1, grad_W2, grad_b2]
            t = 1  # simple Adam step counter per batch (approximate)
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_adam, v_adam = state[i]
                m_adam *= 0.9; m_adam += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m_adam / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, W, C; then T, b1, W2, b2 as float32 LE
    magic = 0x44424D45  # "EMBD" little-endian
    out = struct.pack("<4i", magic, d, W, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class). */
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
    int d = hd[1], W = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256 || W < 1 || W > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * W + W + (long)W * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)W * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(hidden, b1, sizeof(float) * W);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) hidden[w] += t[w];
        }
        for (int w = 0; w < W; w++) if (hidden[w] < 0.0f) hidden[w] = 0.0f;

        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int w = 0; w < W; w++) {
            float hw = hidden[w];
            if (hw == 0.0f) continue;
            for (int c = 0; c < C; c++) scores[c] += hw * W2[(long)w * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```