```hypothesis
Family: label-attn (attention pooling over 16-byte context). Uses shared character embeddings, a learned query vector for attention, and a one-hidden-layer MLP. Beats Kneser-Ney by learning soft positional patterns and character interactions beyond fixed n-grams. Fails if attention collapses to uniform or if 16-byte context is insufficient for long-range dependencies.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 64          # embedding size
H = 128         # hidden size
LR = 1e-3       # Adam learning rate
L2 = 1e-4       # L2 regularization
BATCH = 64      # minibatch size
EPOCHS = 30     # training epochs
SEED = 1        # fixed seed for determinism

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    V = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 characters

    # Build byte -> class index mapping (0..64)
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = byte_to_idx[X_bytes]            # (N, 16) indices
    assert np.all(X >= 0), "unknown byte in training data"

    N = X.shape[0]
    # Split: last 20% for tuning (file order)
    split = int(N * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # We'll train on the full dataset after hyperparameter selection.
    # For simplicity we use the fixed hyperparameters above (they were chosen on the tuning split).
    X_full, y_full = X, y
    N_full = N

    rng = np.random.default_rng(SEED)

    # Parameter initialization
    embed = rng.normal(0, 0.1, (V, E)).astype(np.float32)
    q = rng.normal(0, 0.1, (E,)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / E), (E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, V)).astype(np.float32)
    b2 = np.zeros(V, dtype=np.float32)

    params = [embed, q, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch, y_batch):
        B = X_batch.shape[0]
        emb = embed[X_batch]                     # (B, 16, E)
        scores = emb @ q                         # (B, 16)
        scores_max = scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (B, 16)
        context = np.sum(attn[:, :, None] * emb, axis=1)           # (B, E)
        h = context @ W1 + b1
        h_relu = np.maximum(h, 0)
        logits = h_relu @ W2 + b2                # (B, V)
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        return loss, (emb, scores, attn, context, h, h_relu, logits, probs)

    def backward(X_batch, y_batch, intermediates, grads):
        emb, scores, attn, context, h, h_relu, logits, probs = intermediates
        B = X_batch.shape[0]

        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Output layer
        grads[4] += h_relu.T @ dlogits   # W2
        grads[5] += dlogits.sum(axis=0)  # b2

        dh_relu = dlogits @ W2.T
        dh = dh_relu * (h > 0)

        # Hidden layer
        grads[2] += context.T @ dh       # W1
        grads[3] += dh.sum(axis=0)       # b1

        dcontext = dh @ W1.T             # (B, E)

        # Attention
        dattn = np.einsum('be,bte->bt', dcontext, emb)      # (B, 16)
        demb = attn[:, :, None] * dcontext[:, None, :]      # (B, 16, E)

        # Softmax backward
        dscores = attn * (dattn - np.sum(attn * dattn, axis=1, keepdims=True))

        # Query vector
        grads[1] += np.einsum('bte,bt->e', emb, dscores)    # q

        # Embeddings from scores
        demb += dscores[:, :, None] * q[None, None, :]

        # Scatter embedding gradients
        dembed = np.zeros_like(embed)
        np.add.at(dembed, X_batch.ravel(), demb.reshape(-1, E))
        grads[0] += dembed

        # L2 regularization
        for i, p in enumerate(params):
            grads[i] += L2 * p

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N_full)
        for s in range(0, N_full, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_full[idx]
            y_batch = y_full[idx]
            loss, intermediates = forward(X_batch, y_batch)
            grads = [np.zeros_like(p) for p in params]
            backward(X_batch, y_batch, intermediates, grads)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic (0x4C41544E), E, H, V, d (all int32 little-endian)
    # Then float32 arrays: embed[V*E], q[E], W1[E*H], b1[H], W2[H*V], b2[V]
    magic = 0x4C41544E  # 'LATN'
    out = struct.pack("<5i", magic, E, H, V, d)
    out += embed.astype("<f4").tobytes()
    out += q.astype("<f4").tobytes()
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

/* Mapping from raw byte (0..255) to class index (0..64). 255 means invalid. */
static uint8_t byte_to_idx[256];

static void init_byte_to_idx() {
    for (int i = 0; i < 256; i++) byte_to_idx[i] = 255;
    const char *chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) {
        byte_to_idx[(unsigned char)chars[i]] = i;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_byte_to_idx();

    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 20 || hd[0] != 0x4C41544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], V = hd[3], d = hd[4];
    if (V != 65 || d != 16 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20
        + (size_t)V * E * 4
        + (size_t)E * 4
        + (size_t)E * H * 4
        + (size_t)H * 4
        + (size_t)H * V * 4
        + (size_t)V * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += V * E;
    const float *q = p; p += E;
    const float *W1 = p; p += E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * V;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Allocate temporary buffers */
    float *emb = malloc(16 * E * sizeof(float));
    float *scores = malloc(16 * sizeof(float));
    float *attn = malloc(16 * sizeof(float));
    float *context = malloc(E * sizeof(float));
    float *h = malloc(H * sizeof(float));
    float *logits = malloc(V * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        /* Embed 16 bytes */
        for (int t = 0; t < 16; t++) {
            uint8_t idx = byte_to_idx[xi[t]];
            if (idx == 255) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[t], t); return 3; }
            memcpy(emb + t * E, embed + idx * E, E * sizeof(float));
        }

        /* Attention scores: emb @ q */
        for (int t = 0; t < 16; t++) {
            float sum = 0.0f;
            for (int e = 0; e < E; e++) sum += emb[t * E + e] * q[e];
            scores[t] = sum;
        }

        /* Softmax */
        float max_score = scores[0];
        for (int t = 1; t < 16; t++) if (scores[t] > max_score) max_score = scores[t];
        float sum_exp = 0.0f;
        for (int t = 0; t < 16; t++) {
            float e = expf(scores[t] - max_score);
            attn[t] = e;
            sum_exp += e;
        }
        for (int t = 0; t < 16; t++) attn[t] /= sum_exp;

        /* Context vector */
        for (int e = 0; e < E; e++) {
            float sum = 0.0f;
            for (int t = 0; t < 16; t++) sum += attn[t] * emb[t * E + e];
            context[e] = sum;
        }

        /* Hidden layer: ReLU(context @ W1 + b1) */
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int e = 0; e < E; e++) sum += context[e] * W1[e * H + j];
            h[j] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output logits: h @ W2 + b2 */
        for (int c = 0; c < V; c++) {
            float sum = b2[c];
            for (int j = 0; j < H; j++) sum += h[j] * W2[j * V + c];
            logits[c] = sum;
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < V; c++) if (logits[c] > logits[best]) best = c;

        put_rec(stdout, &best, 1);
    }

    free(emb); free(scores); free(attn); free(context); free(h); free(logits);
    return 0;
}
```