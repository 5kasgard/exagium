```hypothesis
Family: label-wide-deep (linear + shallow MLP on learned embeddings).
Why: The linear model (label-linear) treats each of the 16 context bytes independently; adding a tiny MLP on top of per-position byte embeddings captures pairwise interactions while keeping inference fast (lookup + two small matvecs). The linear part already gives ~33.7% accuracy; the deep branch should push it toward the 39% of label-gbdt at a fraction of the cost.
Failure signal: If dev accuracy stays ≤33.7% or inference cost exceeds ~15k Ir/item, the extra complexity isn't justified.
```

```python
"""Wide & Deep family for fixed-size byte items: linear logits + MLP on embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  magic(0x57444C31), d, C, E, H
  T_lin[d][256][C] (float32), b_lin[C]
  T_emb[d][256][E] (float32)
  W1[d*E][H] (float32), b1[H]
  W2[H][C] (float32), b2[C]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 16        # embedding size per byte
H = 32        # hidden units in deep branch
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Linear branch weights (same as label-linear)
    W_lin = np.zeros((d, 256, C), dtype=np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    # Deep branch: embeddings per position
    Emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    # Hidden layer
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # Output layer
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [W_lin, b_lin, Emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # Linear logits
        lin = np.zeros((len(X_batch), C), dtype=np.float32)
        for j in range(d):
            lin += W_lin[j, X_batch[:, j]]
        lin += b_lin

        # Deep logits
        emb_seq = np.concatenate([Emb[j, X_batch[:, j]] for j in range(d)], axis=1)  # (B, d*E)
        hidden = np.maximum(emb_seq @ W1 + b1, 0)
        deep = hidden @ W2 + b2

        return lin + deep

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = forward(xb)
            grad_out = softmax_grad(logits, yb).astype(np.float32)  # (B, C)

            # Gradients for linear branch
            grad_W_lin = np.zeros_like(W_lin)
            grad_b_lin = np.zeros_like(b_lin)
            for j in range(d):
                # grad_W_lin[j, v, c] += sum_{i: xb[i,j]==v} grad_out[i, c]
                np.add.at(grad_W_lin[j], xb[:, j], grad_out)
            grad_b_lin += grad_out.sum(axis=0)

            # Gradients for deep branch
            emb_seq = np.concatenate([Emb[j, xb[:, j]] for j in range(d)], axis=1)  # (B, d*E)
            hidden_pre = emb_seq @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)

            grad_W2 = hidden.T @ grad_out
            grad_b2 = grad_out.sum(axis=0)

            grad_hidden = grad_out @ W2.T
            grad_hidden[hidden_pre <= 0] = 0.0

            grad_W1 = emb_seq.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)

            grad_emb_seq = grad_hidden @ W1.T  # (B, d*E)
            grad_Emb = np.zeros_like(Emb)
            off = 0
            for j in range(d):
                slice_j = grad_emb_seq[:, off:off+E]
                np.add.at(grad_Emb[j], xb[:, j], slice_j)
                off += E

            # L2 regularization
            grad_W_lin += L2 * W_lin
            grad_b_lin += L2 * b_lin
            grad_Emb += L2 * Emb
            grad_W1 += L2 * W1
            grad_b1 += L2 * b1
            grad_W2 += L2 * W2
            grad_b2 += L2 * b2

            grads = [grad_W_lin, grad_b_lin, grad_Emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # magic, d, C, E, H
    header = struct.pack("<5i", 0x57444C31, d, C, E, H)
    out = header
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    out += Emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Wide & Deep inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=16). Output: one byte class index.
 * Weights format (see train.py):
 *   magic(0x57444C31), d, C, E, H
 *   T_lin[d][256][C], b_lin[C]
 *   T_emb[d][256][E]
 *   W1[d*E][H], b1[H]
 *   W2[H][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x57444C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], H = hd[4];
    if (C < 1 || C > 256 || d < 1 || E < 1 || H < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }

    long expected = 20 +
        4L * d * 256 * C + 4L * C +           // T_lin, b_lin
        4L * d * 256 * E +                    // T_emb
        4L * d * E * H + 4L * H +             // W1, b1
        4L * H * C + 4L * C;                  // W2, b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *T_lin = p; p += (long)d * 256 * C;
    const float *b_lin = p; p += C;
    const float *T_emb = p; p += (long)d * 256 * E;
    const float *W1 = p; p += (long)d * E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *lin_acc = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *deep_acc = malloc(sizeof(float) * C);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear branch
        for (int c = 0; c < C; c++) lin_acc[c] = b_lin[c];
        for (int j = 0; j < d; j++) {
            const float *w = T_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) lin_acc[c] += w[c];
        }

        // Deep branch: concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = T_emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * E; idx++) sum += emb_concat[idx] * W1[(long)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) deep_acc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) deep_acc[c] += hv * w[c];
        }

        // Combine
        for (int c = 0; c < C; c++) logits[c] = lin_acc[c] + deep_acc[c];

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(lin_acc); free(emb_concat); free(hidden); free(deep_acc); free(logits);
    return 0;
}
```