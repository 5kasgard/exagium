```hypothesis
Family label-embmlp: shared byte embeddings + positional embeddings + 2-layer MLP. Beats Kneser-Ney by learning distributed character representations that generalize across positions and capture syntactic/semantic similarities (e.g., vowels cluster, case pairs) which fixed n-grams miss. If dev accuracy ≤ 0.51, the 16-byte context lacks sufficient signal for embeddings to outperform carefully smoothed n-grams.
```
```python
"""label-embmlp: shared byte embeddings + positional embeddings + 2-layer ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x42454D4C, d, E, H, C; float32 emb[256*E], pos_emb[d*E], W1[d*E*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

E, H = 32, 256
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Embeddings: 256 x E, positional: d x E
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.1, (d, E))).astype(np.float32)
    # MLP: d*E -> H -> C
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward: gather embeddings + positional, concat, MLP
            x_emb = emb[xb] + pos_emb[None, :, :]          # (bsz, d, E)
            x_cat = x_emb.reshape(bsz, d * E)              # (bsz, d*E)
            h = x_cat @ W1 + b1                            # (bsz, H)
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2                      # (bsz, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (bsz, C)

            # Backprop
            grad_h_relu = grad_logits @ W2.T               # (bsz, H)
            grad_h = grad_h_relu * (h > 0)                 # (bsz, H)
            grad_W2 = h_relu.T @ grad_logits + L2 * W2     # (H, C)
            grad_b2 = grad_logits.sum(0)                   # (C,)
            grad_W1 = x_cat.T @ grad_h + L2 * W1           # (d*E, H)
            grad_b1 = grad_h.sum(0)                        # (H,)

            # Gradient wrt concatenated embeddings
            grad_x_cat = grad_h @ W1.T                     # (bsz, d*E)
            grad_x_emb = grad_x_cat.reshape(bsz, d, E)     # (bsz, d, E)

            # Scatter back to emb and pos_emb
            grad_emb = np.zeros_like(emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_pos_emb += grad_x_emb.sum(0)

            grads = [grad_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x42454D4C  # "LMEB"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x42454D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *pos_emb = emb + 256L * E;
    const float *W1 = pos_emb + (long)d * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *xcat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // xcat = concat_j (emb[xi[j]] + pos_emb[j])
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            float *dst = xcat + (long)j * E;
            for (int k = 0; k < E; k++) dst[k] = e[k] + pe[k];
        }

        // h = ReLU(xcat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + (long)u;
            for (int v = 0; v < d * E; v++) sum += xcat[v] * w[(long)v * H];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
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