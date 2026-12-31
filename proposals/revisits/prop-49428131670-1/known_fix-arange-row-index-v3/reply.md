```hypothesis
Family: label-embmlp (positional character embeddings + one-hidden-layer MLP).
Why: Character-level language modeling benefits from learned embeddings that capture semantic similarity between characters (e.g., vowels, consonants) and positional context. A small MLP on top of concatenated positional embeddings can model non-linear interactions beyond n-grams. With 16 positions, 65 chars, emb_dim=8, hidden=64, the model has ~20k parameters, fitting in cache for fast inference.
Failure sign: If dev accuracy <= 0.5157 (label-kn) or inference cost > 50k Ir/item, the family does not beat the target.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
EMB_DIM = 8
HIDDEN = 64
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES = 600000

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
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = byte_to_class[X_bytes]
    n, d = X.shape
    C = card["classes"]

    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / (C + EMB_DIM))
    emb = (rng.uniform(-scale, scale, (d, C, EMB_DIM))).astype(np.float32)

    in_dim = d * EMB_DIM
    scale1 = math.sqrt(6.0 / (in_dim + HIDDEN))
    W1 = (rng.uniform(-scale1, scale1, (in_dim, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)

    scale2 = math.sqrt(6.0 / (HIDDEN + C))
    W2 = (rng.uniform(-scale2, scale2, (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(train_X))
        for s in range(0, len(train_X), BATCH):
            idx = order[s:s+BATCH]
            x_batch = train_X[idx]
            y_batch = train_y[idx]
            B = len(idx)

            emb_batch = emb[np.arange(d), x_batch.T].transpose(1,0,2)
            flat = emb_batch.reshape(B, -1)
            h = flat @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_flat = grad_h @ W1.T
            grad_emb_batch = grad_flat.reshape(B, d, EMB_DIM)

            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], x_batch[:, j], grad_emb_batch[:, j, :])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x454D4244
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    out += byte_to_class.astype(np.uint8).tobytes()
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], HIDDEN = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    unsigned char *byte_to_class = wb + 20;
    float *emb = (float *)(byte_to_class + 256);
    float *W1 = emb + (long)d * C * EMB_DIM;
    float *b1 = W1 + (long)d * EMB_DIM * HIDDEN;
    float *W2 = b1 + HIDDEN;
    float *b2 = W2 + (long)HIDDEN * C;

    long expected = 20 + 256 + (long)d * C * EMB_DIM * 4 + (long)d * EMB_DIM * HIDDEN * 4 + HIDDEN * 4 + (long)HIDDEN * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * HIDDEN);
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * EMB_DIM);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            unsigned char cls = byte_to_class[xi[j]];
            if (cls >= C) { fprintf(stderr, "unknown byte %d at pos %d\n", xi[j], j); return 3; }
            const float *src = emb + ((long)j * C + cls) * EMB_DIM;
            float *dst = emb_concat + j * EMB_DIM;
            memcpy(dst, src, EMB_DIM * sizeof(float));
        }
        for (int h = 0; h < HIDDEN; h++) {
            float sum = b1[h];
            for (int in = 0; in < d * EMB_DIM; in++) {
                sum += emb_concat[in] * W1[(long)in * HIDDEN + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```