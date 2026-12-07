```hypothesis
The label-rnn family uses a vanilla RNN with learned character embeddings to process the 16-byte context sequentially. It should beat Kneser-Ney because the RNN can model dependencies across the full 16-byte window (longer than typical n-gram orders) and the embedding layer captures character similarities. If dev accuracy does not exceed 0.5157, it shows the training set is too small for neural sequence models to outperform heavily smoothed n-grams.
```

```python
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN = 64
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
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    X = byte_to_class[X_bytes]
    assert (X >= 0).all(), "Unknown byte in input"

    rng = np.random.default_rng(SEED)
    E = rng.normal(0, 0.01, (65, EMB_DIM)).astype(np.float32)
    W_x = rng.normal(0, np.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN)).astype(np.float32)
    W_h = rng.normal(0, np.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN)).astype(np.float32)
    b = np.zeros(HIDDEN, dtype=np.float32)
    W_out = rng.normal(0, np.sqrt(2.0 / HIDDEN), (HIDDEN, 65)).astype(np.float32)
    b_out = np.zeros(65, dtype=np.float32)

    params = [E, W_x, W_h, b, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            B = X_batch.shape[0]

            h = np.zeros((B, HIDDEN), dtype=np.float32)
            hs = np.zeros((B, 17, HIDDEN), dtype=np.float32)
            embs = np.zeros((B, 16, EMB_DIM), dtype=np.float32)
            for step in range(16):
                emb = E[X_batch[:, step]]
                embs[:, step] = emb
                a = emb @ W_x + h @ W_h + b
                h = np.tanh(a)
                hs[:, step + 1] = h

            logits = h @ W_out + b_out
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W_out = hs[:, 16].T @ grad_logits
            grad_b_out = grad_logits.sum(axis=0)

            grad_h = grad_logits @ W_out.T
            grad_W_x = np.zeros_like(W_x)
            grad_W_h = np.zeros_like(W_h)
            grad_b = np.zeros_like(b)
            grad_E = np.zeros_like(E)

            for step in reversed(range(16)):
                h_t = hs[:, step + 1]
                h_prev = hs[:, step]
                emb = embs[:, step]
                grad_a = grad_h * (1 - h_t * h_t)
                grad_W_x += emb.T @ grad_a
                grad_W_h += h_prev.T @ grad_a
                grad_b += grad_a.sum(axis=0)
                grad_emb = grad_a @ W_x.T
                np.add.at(grad_E, X_batch[:, step], grad_emb)
                grad_h = grad_a @ W_h.T

            grad_W_x += L2 * W_x
            grad_W_h += L2 * W_h
            grad_b += L2 * b
            grad_W_out += L2 * W_out
            grad_b_out += L2 * b_out
            grad_E += L2 * E

            grads = [grad_E, grad_W_x, grad_W_h, grad_b, grad_W_out, grad_b_out]
            global_norm = np.sqrt(sum(np.sum(g * g) for g in grads))
            if global_norm > 1.0:
                scale = 1.0 / global_norm
                grads = [g * scale for g in grads]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    E_full = np.zeros((256, EMB_DIM), dtype=np.float32)
    for b_val in range(256):
        cls = byte_to_class[b_val]
        if cls >= 0:
            E_full[b_val] = E[cls]

    magic = 0x524E4E4C  # 'LNNR'
    header = struct.pack("<5i", magic, EMB_DIM, HIDDEN, 65, 16)
    data = header
    data += E_full.astype("<f4").tobytes()
    data += W_x.astype("<f4").tobytes()
    data += W_h.astype("<f4").tobytes()
    data += b.astype("<f4").tobytes()
    data += W_out.astype("<f4").tobytes()
    data += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(data)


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
    if (nw < 20 || hd[0] != 0x524E4E4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int emb_dim = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C != 65 || d != 16 || emb_dim <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (256L * emb_dim + (long)emb_dim * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E_full = p; p += 256 * emb_dim;
    const float *W_x = p; p += emb_dim * H;
    const float *W_h = p; p += H * H;
    const float *b = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *acc = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * H);
        for (int step = 0; step < d; step++) {
            const float *emb = E_full + xi[step] * emb_dim;
            for (int j = 0; j < H; j++) {
                float sum = b[j];
                for (int k = 0; k < emb_dim; k++) sum += emb[k] * W_x[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_h[k * H + j];
                acc[j] = tanhf(sum);
            }
            memcpy(h, acc, sizeof(float) * H);
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```