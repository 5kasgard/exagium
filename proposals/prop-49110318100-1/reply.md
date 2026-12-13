```hypothesis
A character-level CNN with 32-d embeddings and max-pooled convolutions over n-grams of length 1–5 (32 filters each) captures local sequential structure more effectively than linear or count-based models. With ~34k parameters trained discriminatively via Adam, it should surpass Kneser-Ney's 0.5157 on this 24k-example task. Failure to beat 0.5157 would indicate the dataset is too small for neural models to overcome Kneser-Ney's strong inductive bias.
```

```python
"""label-cnn: character-level CNN with embeddings and max-pooled n-gram filters.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embed 256->32, conv filters 32 per width 1..5 (total 160), global max-pool, dense to 65 classes.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

E = 32
FILTERS_PER_WIDTH = 32
WIDTHS = [1, 2, 3, 4, 5]
TOTAL_FILTERS = FILTERS_PER_WIDTH * len(WIDTHS)
C = 65
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng):
    # embedding: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # filters: list of (F, w, E)
    filters = []
    for w in WIDTHS:
        fan_in = w * E
        f = (rng.uniform(-1, 1, (FILTERS_PER_WIDTH, w, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        filters.append(f)
    # dense: TOTAL_FILTERS x C
    dense_w = (rng.uniform(-1, 1, (TOTAL_FILTERS, C)) * math.sqrt(6.0 / TOTAL_FILTERS)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    return emb, filters, dense_w, dense_b


def forward(emb, filters, dense_w, dense_b, X):
    """X: (n, 16) uint8 -> logits (n, C)"""
    n = X.shape[0]
    # embed
    x_emb = emb[X]  # (n, 16, E)
    pool_out = np.zeros((n, TOTAL_FILTERS), np.float32)
    idx = 0
    for w, f in zip(WIDTHS, filters):
        # x_emb: (n, 16, E), f: (F, w, E)
        # patches: (n, 16-w+1, w, E)
        patches = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1, 2))  # (n, 16-w+1, 1, w, E)
        patches = patches.squeeze(2)  # (n, 16-w+1, w, E)
        # einsum: npwe,fwe->npf
        conv = np.einsum('npwe,fwe->npf', patches, f)  # (n, 16-w+1, F)
        pool = conv.max(axis=1)  # (n, F)
        pool_out[:, idx:idx + FILTERS_PER_WIDTH] = pool
        idx += FILTERS_PER_WIDTH
    logits = pool_out @ dense_w + dense_b
    return logits, pool_out, x_emb


def backward(emb, filters, dense_w, dense_b, X, y, logits, pool_out, x_emb):
    n = X.shape[0]
    # softmax gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n  # (n, C)
    # dense grad
    grad_dense_w = pool_out.T @ probs + L2 * dense_w
    grad_dense_b = probs.sum(axis=0)
    # pool_out grad
    grad_pool = probs @ dense_w.T  # (n, TOTAL_FILTERS)
    # backprop through max-pool and conv
    grad_emb = np.zeros_like(x_emb)
    grad_filters = []
    idx = 0
    for w, f in zip(WIDTHS, filters):
        grad_f = np.zeros_like(f)
        patches = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1, 2)).squeeze(2)  # (n, P, w, E)
        conv = np.einsum('npwe,fwe->npf', patches, f)  # (n, P, F)
        # max positions
        max_pos = conv.argmax(axis=1)  # (n, F)
        # scatter grad_pool[:, idx:idx+F] to patches at max_pos
        for i in range(n):
            for j in range(FILTERS_PER_WIDTH):
                p = max_pos[i, j]
                grad_filters_patch = probs[i] @ dense_w[idx + j]  # scalar? no, grad_pool[i, idx+j] is scalar
                g = grad_pool[i, idx + j]
                # gradient wrt patch at position p
                grad_emb[i, p:p + w] += g * f[j]
                grad_f[j] += g * patches[i, p]
        grad_filters.append(grad_f + L2 * f)
        idx += FILTERS_PER_WIDTH
    # embedding grad: accumulate from grad_emb via X indices
    grad_emb_full = np.zeros_like(emb)
    np.add.at(grad_emb_full, X.ravel(), grad_emb.ravel())
    grad_emb_full += L2 * emb
    return grad_emb_full, grad_filters, grad_dense_w, grad_dense_b


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16 and card["classes"] == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    emb, filters, dense_w, dense_b = init_params(rng)
    params = [emb] + filters + [dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool_out, x_emb = forward(emb, filters, dense_w, dense_b, xb)
            grads = backward(emb, filters, dense_w, dense_b, xb, yb, logits, pool_out, x_emb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    # magic 0x434E4E43 ('CNNC'), d=16, C=65, E=32, num_widths=5, filters_per_width=32, total_filters=160
    out = struct.pack("<7i", 0x434E4E43, 16, 65, 32, 5, 32, 160)
    out += emb.astype("<f4").tobytes()
    for f in filters:
        out += f.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], num_widths = hd[4], filters_per_width = hd[5], total_filters = hd[6];
    if (d != 16 || C != 65 || E != 32 || num_widths != 5 || filters_per_width != 32 || total_filters != 160) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    int widths[5] = {1,2,3,4,5};
    long expected = 28 + 4L*(256L*E + (1+2+3+4+5)*filters_per_width*E + total_filters*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *emb = p; p += 256 * E;
    const float *filters[5];
    for (int wi = 0; wi < 5; wi++) {
        filters[wi] = p; p += filters_per_width * widths[wi] * E;
    }
    const float *dense_w = p; p += total_filters * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(16 * E * sizeof(float));
    float *pool_out = malloc(total_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *conv_buf = malloc(16 * filters_per_width * sizeof(float));  // max 16 positions

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        // embed
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }
        // conv + max-pool
        int pool_idx = 0;
        for (int wi = 0; wi < 5; wi++) {
            int w = widths[wi];
            const float *f = filters[wi];
            int P = 16 - w + 1;
            for (int fi = 0; fi < filters_per_width; fi++) {
                float maxv = -1e30f;
                for (int pi = 0; pi < P; pi++) {
                    float sum = 0.0f;
                    for (int o = 0; o < w; o++) {
                        const float *patch = x_emb + (pi + o) * E;
                        const float *wgt = f + (fi * w + o) * E;
                        for (int e = 0; e < E; e++) sum += patch[e] * wgt[e];
                    }
                    if (sum > maxv) maxv = sum;
                }
                pool_out[pool_idx++] = maxv;
            }
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int tf = 0; tf < total_filters; tf++) sum += pool_out[tf] * dense_w[tf * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```