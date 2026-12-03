```hypothesis
Family: label-convngram — a shallow 1D CNN over learned byte embeddings with filter widths 1–4, global max-pooling, and a linear head.
Why: Character-level next-byte prediction is dominated by local n-gram statistics; convolutions capture these with weight sharing across the 16-byte context, improving data efficiency over position-specific one-hot (label-linear) and fixed-count interpolation (label-kn). Max-pooling adds invariance to exact pattern position.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) at ≥ 2× its instruction cost, or non-reproducible weights.
```
```python
"""label-convngram: 1D CNN over byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256, E) -> Conv1D widths [1,2,3,4] with F filters each, ReLU, global max-pool -> Linear(4F, 65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(50, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
F = 16          # filters per width
WIDTHS = [1, 2, 3, 4]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 50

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
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    rng = np.random.default_rng(SEED)

    # Embedding
    Emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)

    # Conv filters: for each width, F filters of shape (width, E)
    conv_W = []
    conv_b = []
    for w in WIDTHS:
        fan_in = w * E
        W = (rng.uniform(-1, 1, (F, w, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_W.append(W)
        conv_b.append(b)

    # Linear head: 4F -> C
    W_out = (rng.uniform(-1, 1, (4*F, C)) * math.sqrt(6.0 / (4*F))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [Emb] + conv_W + conv_b + [W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, 16)
            yb = y[idx]           # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, 16, E)
            x_emb = Emb[xb]       # (B, 16, E)

            # Conv + ReLU + max-pool for each width
            pooled = []           # list of (B, F)
            for wi, w in enumerate(WIDTHS):
                W = conv_W[wi]    # (F, w, E)
                b = conv_b[wi]    # (F,)
                # Valid convolution: output length = 16 - w + 1
                out_len = d - w + 1
                # Compute conv: (B, out_len, F)
                # Using im2col-like approach: for each position, dot with filter
                conv_out = np.zeros((B, out_len, F), np.float32)
                for p in range(out_len):
                    # x_emb[:, p:p+w, :] -> (B, w, E)
                    # W -> (F, w, E)
                    # Result: (B, F)
                    conv_out[:, p, :] = np.einsum('bwe,fwe->bf', x_emb[:, p:p+w, :], W)
                conv_out += b
                # ReLU
                np.maximum(conv_out, 0, out=conv_out)
                # Global max-pool over time
                pooled.append(conv_out.max(axis=1))  # (B, F)

            # Concatenate pooled features: (B, 4F)
            h = np.concatenate(pooled, axis=1)

            # Linear head
            logits = h @ W_out + b_out  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop
            grad_h = grad_logits @ W_out.T  # (B, 4F)
            grad_W_out = h.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)

            # Backprop through max-pool and conv
            grad_conv = []  # list of (B, out_len, F) before ReLU
            offset = 0
            for wi, w in enumerate(WIDTHS):
                out_len = d - w + 1
                grad_pooled = grad_h[:, offset:offset+F]  # (B, F)
                # Max-pool gradient: route to max positions
                # Recompute conv_out to find max positions
                W = conv_W[wi]
                conv_out = np.zeros((B, out_len, F), np.float32)
                for p in range(out_len):
                    conv_out[:, p, :] = np.einsum('bwe,fwe->bf', x_emb[:, p:p+w, :], W)
                conv_out += conv_b[wi]
                relu_mask = (conv_out > 0).astype(np.float32)
                # Argmax over time for each (B, F)
                max_pos = conv_out.argmax(axis=1)  # (B, F)
                grad_conv_wi = np.zeros((B, out_len, F), np.float32)
                for b in range(B):
                    for f in range(F):
                        grad_conv_wi[b, max_pos[b, f], f] = grad_pooled[b, f]
                grad_conv_wi *= relu_mask
                grad_conv.append(grad_conv_wi)
                offset += F

            # Gradients for conv filters and embedding
            grad_conv_W = []
            grad_conv_b = []
            grad_x_emb = np.zeros_like(x_emb)
            for wi, w in enumerate(WIDTHS):
                W = conv_W[wi]
                g = grad_conv[wi]  # (B, out_len, F)
                # grad_W: (F, w, E)
                gW = np.zeros_like(W)
                for p in range(d - w + 1):
                    # g[:, p, :] (B, F) @ x_emb[:, p:p+w, :] (B, w, E) -> (F, w, E)
                    gW += np.einsum('bf,bwe->fwe', g[:, p, :], x_emb[:, p:p+w, :])
                gW += L2 * W
                grad_conv_W.append(gW)
                grad_conv_b.append(g.sum(axis=(0,1)))

                # grad_x_emb contribution
                for p in range(d - w + 1):
                    # g[:, p, :] (B, F) @ W (F, w, E) -> (B, w, E)
                    grad_x_emb[:, p:p+w, :] += np.einsum('bf,fwe->bwe', g[:, p, :], W)

            # Embedding gradient
            grad_Emb = np.zeros_like(Emb)
            np.add.at(grad_Emb, xb, grad_x_emb)
            grad_Emb += L2 * Emb

            # Assemble gradients
            grads = [grad_Emb] + grad_conv_W + grad_conv_b + [grad_W_out, grad_b_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E5631 ('CNV1')
    # int32: magic, d, E, F, num_widths, C
    # float32: Emb[256*E]
    # for each width: conv_W[F*w*E], conv_b[F]
    # float32: W_out[4F*C], b_out[C]
    num_widths = len(WIDTHS)
    header = struct.pack("<6i", 0x434E5631, d, E, F, num_widths, C)
    blob = header
    blob += Emb.astype("<f4").tobytes()
    for wi, w in enumerate(WIDTHS):
        blob += conv_W[wi].astype("<f4").tobytes()
        blob += conv_b[wi].astype("<f4").tobytes()
    blob += W_out.astype("<f4").tobytes()
    blob += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```
```c
/* label-convngram inference: ./infer weights.bin in.rec N
 * 1D CNN over byte embeddings: Embed(256,E) -> Conv1D widths[1,2,3,4] F filters each, ReLU, global max-pool -> Linear(4F,65).
 * Weights layout (little-endian):
 *   int32 magic=0x434E5631, d=16, E, F, num_widths=4, C=65
 *   float32 Emb[256*E]
 *   for each width w in [1,2,3,4]: float32 conv_W[F*w*E], conv_b[F]
 *   float32 W_out[4F*C], b_out[C] */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], num_widths = hd[4], C = hd[5];
    if (d != 16 || num_widths != 4 || C != 65 || E <= 0 || F <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    int widths[4] = {1, 2, 3, 4};

    /* compute expected weight size */
    long exp = 24
        + 256L * E
        + (1+2+3+4) * (long)F * E
        + 4L * F
        + 4L * F * C
        + C;
    if (nw != 4 + exp * 4) { fprintf(stderr, "bad weights size: got %ld exp %ld\n", nw, 4 + exp * 4); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *Emb = p; p += 256 * E;
    const float *conv_W[4];
    const float *conv_b[4];
    for (int wi = 0; wi < 4; wi++) {
        int w = widths[wi];
        conv_W[wi] = p; p += F * w * E;
        conv_b[wi] = p; p += F;
    }
    const float *W_out = p; p += 4 * F * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* buffers */
    float *x_emb = malloc(d * E * sizeof(float));      // 16 * E
    float *conv_out = malloc(16 * F * sizeof(float));  // max out_len=16
    float *pooled = malloc(4 * F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup */
        for (int t = 0; t < d; t++) {
            const float *e = Emb + xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        /* Conv + ReLU + max-pool for each width */
        int poff = 0;
        for (int wi = 0; wi < 4; wi++) {
            int w = widths[wi];
            int out_len = d - w + 1;
            const float *W = conv_W[wi];
            const float *b = conv_b[wi];

            for (int f = 0; f < F; f++) {
                float maxv = -1e30f;
                for (int t = 0; t < out_len; t++) {
                    float sum = b[f];
                    const float *xf = W + f * w * E;
                    for (int u = 0; u < w; u++) {
                        const float *xe = x_emb + (t + u) * E;
                        for (int v = 0; v < E; v++) sum += xe[v] * xf[u * E + v];
                    }
                    if (sum > 0 && sum > maxv) maxv = sum;
                }
                if (maxv < 0) maxv = 0;
                pooled[poff++] = maxv;
            }
        }

        /* Linear head */
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int j = 0; j < 4 * F; j++) {
            float hj = pooled[j];
            if (hj != 0.0f) {
                const float *wj = W_out + j * C;
                for (int c = 0; c < C; c++) scores[c] += hj * wj[c];
            }
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(scores);
    if (x) free(x);
    return 0;
}
```