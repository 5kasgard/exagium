```hypothesis
Family: label-neural-backoff (context-dependent n-gram interpolation)
Why: Kneser-Ney uses fixed interpolation weights; a small MLP predicting order weights from the 16-byte context adapts to local structure (e.g., trusting high-order n-grams in predictable sequences, backing off in uncertain ones). Tinyshakespeare's mix of regular/formal text should benefit.
Failure signal: dev accuracy ≤ 0.51 (context-dependent interpolation doesn't improve over Kneser-Ney's 0.5157).
```
```python
import json, math, struct, sys
import numpy as np

MAX_ORDER = 6
TABLE_SIZES = [256, 4096, 16384, 32768, 32768, 32768]
EMBED_DIM = 8
HIDDEN_DIM = 32
SMOOTHING = 1.0
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20

FNV_OFFSET = 2166136261
FNV_PRIME = 16777619

def fnv1a_bytes(buf, start, length):
    h = FNV_OFFSET
    for i in range(start, start + length):
        h ^= buf[i]
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Build count tables
    counts = [np.zeros((size, C), dtype=np.int32) for size in TABLE_SIZES]
    for i in range(n):
        ctx = X[i]
        lab = y[i]
        for order in range(MAX_ORDER):
            length = order + 1
            start = d - length
            h = fnv1a_bytes(ctx, start, length) % TABLE_SIZES[order]
            counts[order][h, lab] += 1

    # Smoothed probabilities (float32)
    probs = []
    for order in range(MAX_ORDER):
        p = counts[order].astype(np.float32)
        p += SMOOTHING
        p /= p.sum(axis=1, keepdims=True)
        probs.append(p)

    # Embeddings and MLP params
    embed = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * EMBED_DIM, HIDDEN_DIM)) * math.sqrt(6.0 / (d * EMBED_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN_DIM, MAX_ORDER)) * math.sqrt(6.0 / HIDDEN_DIM)).astype(np.float32)
    b2 = np.zeros(MAX_ORDER, np.float32)

    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def mlp_forward(ctx_batch):
        # ctx_batch: (B, 16) uint8
        B = ctx_batch.shape[0]
        x = embed[ctx_batch].reshape(B, -1)  # (B, 128)
        h = x @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        return w, x, h

    def get_ngram_probs(ctx_batch, order):
        B = ctx_batch.shape[0]
        length = order + 1
        start = d - length
        out = np.zeros((B, C), np.float32)
        for i in range(B):
            h = fnv1a_bytes(ctx_batch[i], start, length) % TABLE_SIZES[order]
            out[i] = probs[order][h]
        return out

    for epoch in range(EPOCHS):
        order_idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order_idx[s:s+BATCH]
            ctx = X[idx]
            labs = y[idx]
            B = len(idx)

            # Forward
            w, x, h = mlp_forward(ctx)  # w: (B, 6)
            combined = np.zeros((B, C), np.float32)
            ngram_probs_list = []
            for order in range(MAX_ORDER):
                p = get_ngram_probs(ctx, order)
                ngram_probs_list.append(p)
                combined += w[:, order:order+1] * p

            # Loss & gradients
            log_combined = np.log(combined + 1e-12)
            loss = -log_combined[np.arange(B), labs].mean()

            # dL/dcombined
            dcombined = np.zeros((B, C), np.float32)
            dcombined[np.arange(B), labs] = -1.0 / (combined[np.arange(B), labs] + 1e-12)
            dcombined /= B

            # dL/dw (B, 6)
            dw = np.zeros((B, MAX_ORDER), np.float32)
            for order in range(MAX_ORDER):
                dw[:, order] = np.sum(dcombined * ngram_probs_list[order], axis=1)

            # dL/dlogits = dw * w * (I - w^T)  (softmax grad)
            dlogits = w * (dw - np.sum(w * dw, axis=1, keepdims=True))

            # Backprop MLP
            # dL/dW2 = h.T @ dlogits
            # dL/db2 = sum(dlogits, axis=0)
            # dL/dh = dlogits @ W2.T * (h > 0)
            # dL/dW1 = x.T @ dh
            # dL/db1 = sum(dh, axis=0)
            # dL/dx = dh @ W1.T
            # dL/dembed: scatter add from dL/dx

            dW2 = h.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dh = (dlogits @ W2.T) * (h > 0)
            dW1 = x.T @ dh
            db1 = dh.sum(axis=0)
            dx = dh @ W1.T  # (B, 128)
            dx = dx.reshape(B, d, EMBED_DIM)

            dembed = np.zeros_like(embed)
            for i in range(B):
                for j in range(d):
                    dembed[ctx[i, j]] += dx[i, j]

            grads = [dembed, dW1, db1, dW2, db2]

            # Adam update with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i in (1, 3):  # W1, W2
                    gr = gr + L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x4E42414B ('NBAC')
    # Config: max_order, embed_dim, hidden_dim, d, C, table_sizes[6]
    # Data: probs[6] (each table_size x C float32), embed (256 x embed_dim), W1, b1, W2, b2
    header = struct.pack("<7i", 0x4E42414B, MAX_ORDER, EMBED_DIM, HIDDEN_DIM, d, C, 0)
    header += struct.pack("<6i", *TABLE_SIZES)
    out = header
    for order in range(MAX_ORDER):
        out += probs[order].astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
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

static uint32_t fnv1a(const unsigned char *buf, int start, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= buf[start + i];
        h *= 16777619u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 28 || hd[0] != 0x4E42414B) { fprintf(stderr, "bad weights\n"); return 3; }
    int max_order = hd[1], embed_dim = hd[2], hidden_dim = hd[3], d = hd[4], C = hd[5];
    if (d != 16 || max_order != 6 || C != 65) { fprintf(stderr, "unexpected config\n"); return 3; }
    int table_sizes[6];
    memcpy(table_sizes, hd + 7, 6 * sizeof(int32_t));
    unsigned char *ptr = wb + 28;
    float *probs[6];
    for (int o = 0; o < 6; o++) {
        int sz = table_sizes[o];
        probs[o] = (float *)ptr;
        ptr += sz * C * sizeof(float);
    }
    float *embed = (float *)ptr; ptr += 256 * embed_dim * sizeof(float);
    float *W1 = (float *)ptr; ptr += d * embed_dim * hidden_dim * sizeof(float);
    float *b1 = (float *)ptr; ptr += hidden_dim * sizeof(float);
    float *W2 = (float *)ptr; ptr += hidden_dim * max_order * sizeof(float);
    float *b2 = (float *)ptr; ptr += max_order * sizeof(float);
    if (ptr - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_embed = malloc(d * embed_dim * sizeof(float));
    float *hidden = malloc(hidden_dim * sizeof(float));
    float *logits = malloc(max_order * sizeof(float));
    float *weights = malloc(max_order * sizeof(float));
    float *combined = malloc(C * sizeof(float));
    float *ngram_prob = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * embed_dim;
            memcpy(x_embed + j * embed_dim, e, embed_dim * sizeof(float));
        }

        // MLP forward: x_embed (128) -> hidden (32) ReLU -> logits (6)
        for (int h = 0; h < hidden_dim; h++) {
            float sum = b1[h];
            for (int in = 0; in < d * embed_dim; in++) sum += x_embed[in] * W1[in * hidden_dim + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int o = 0; o < max_order; o++) {
            float sum = b2[o];
            for (int h = 0; h < hidden_dim; h++) sum += hidden[h] * W2[h * max_order + o];
            logits[o] = sum;
        }
        // Softmax
        float max_logit = logits[0];
        for (int o = 1; o < max_order; o++) if (logits[o] > max_logit) max_logit = logits[o];
        float sum_exp = 0;
        for (int o = 0; o < max_order; o++) {
            weights[o] = expf(logits[o] - max_logit);
            sum_exp += weights[o];
        }
        for (int o = 0; o < max_order; o++) weights[o] /= sum_exp;

        // Combine n-gram probs
        memset(combined, 0, C * sizeof(float));
        for (int o = 0; o < max_order; o++) {
            int len = o + 1;
            int start = d - len;
            uint32_t h = fnv1a(xi, start, len) % table_sizes[o];
            const float *p = probs[o] + h * C;
            float w = weights[o];
            for (int c = 0; c < C; c++) combined[c] += w * p[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (combined[c] > combined[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```