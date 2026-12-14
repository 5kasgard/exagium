```hypothesis
Family: label-ngram-mlp. Combines hashed n-gram counts (orders 1–5) from the 16-byte context with a one-hidden-layer ReLU MLP (2048→128→65). The n-gram counts capture the statistical strength of Kneser-Ney; the MLP learns non-linear interactions to resolve ambiguities. Trained with Adam (lr=1e-3, L2=1e-5) for 50 epochs. If dev accuracy < 0.50, the hypothesis fails.
```

```python
import json, struct, sys, math

import numpy as np

# Hyperparameters
B = 2048          # hash buckets
H = 128           # hidden size
MAX_ORDER = 5     # maximum n-gram order
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 50


def fnv1a_32(data):
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def context_to_features(ctx, B, max_order):
    feat = np.zeros(B, dtype=np.float32)
    n = len(ctx)
    for i in range(n):
        for L in range(1, max_order + 1):
            if i + L <= n:
                ngram = ctx[i:i + L]
                h = fnv1a_32(ngram) % B
                feat[h] += 1.0
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    if len(X_recs) != len(y_recs):
        sys.exit("record count mismatch")
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    n = len(X_recs)

    # Precompute features
    X_feat = np.zeros((n, B), dtype=np.float32)
    for i, ctx in enumerate(X_recs):
        X_feat[i] = context_to_features(ctx, B, MAX_ORDER)
    X_feat = np.log1p(X_feat)  # log(1 + count)

    rng = np.random.default_rng(SEED)
    # MLP: input B -> H -> C
    W1 = (rng.normal(0, math.sqrt(2.0 / B), (B, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_feat[idx]
            yy = y[idx]

            # Forward
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            # Backprop
            grad_W2 = h_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h
            grad_b1 = grad_h.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                if i in (0, 2):  # L2 on weights only
                    p -= LR * L2 * p

    # Save weights
    magic = 0x4E474D4C  # 'NGML'
    out = struct.pack("<5I", magic, B, H, C, MAX_ORDER)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x4E474D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int B = hd[1], H = hd[2], C = hd[3], MAX_ORDER = hd[4];
    if (C < 1 || C > 256 || B <= 0 || H <= 0 || MAX_ORDER < 1 || MAX_ORDER > 16) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20 + (long)B * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *W1 = (float *)(wb + 20);
    float *b1 = W1 + (long)B * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * B);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(feat, 0, sizeof(float) * B);
        for (int start = 0; start < 16; start++) {
            for (int L = 1; L <= MAX_ORDER; L++) {
                if (start + L > 16) break;
                uint32_t h = fnv1a_32(xi + start, L) % B;
                feat[h] += 1.0f;
            }
        }
        for (int b = 0; b < B; b++) feat[b] = log1pf(feat[b]);

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int b = 0; b < B; b++) sum += feat[b] * W1[(long)b * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```