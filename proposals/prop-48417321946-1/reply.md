```hypothesis
A position-aware character embedding model with a residual MLP block: each of the 16 context bytes is mapped via a learned 32-dim embedding (shared across positions) plus a positional embedding, summed, then concatenated into a 512-dim vector. A two-layer MLP (512→128→65) with ReLU, layer-norm, and a residual connection around the hidden layer captures both local n-gram statistics and longer-range dependencies that Kneser-Ney misses. If dev accuracy ≤ 0.5157, the inductive bias does not surpass the strong interpolated n-gram baseline.
```
```python
"""Position-aware embedding + residual MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x43484152), d, C, D, H  (int32 x5)
  char_emb[256*D], pos_emb[d*D], W1[d*D*H], b1[H], W2[H*C], b2[C]  (float32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
D = 32          # embedding dimension
H = 128         # hidden dimension
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
LN_EPS = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def layer_norm(x, gamma, beta):
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (x - mean) / np.sqrt(var + LN_EPS) * gamma + beta

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # char_emb: 256 x D, pos_emb: d x D
    char_emb = (rng.normal(0, 0.02, (256, D))).astype(np.float32)
    pos_emb  = (rng.normal(0, 0.02, (d, D))).astype(np.float32)
    # MLP: (d*D) -> H -> C
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    ln_gamma = np.ones(H, np.float32)
    ln_beta  = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [char_emb, pos_emb, W1, b1, ln_gamma, ln_beta, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Embedding lookup + positional sum
            # xb: (bs, d) uint8 -> (bs, d, D)
            ce = char_emb[xb] + pos_emb[None, :, :]   # (bs, d, D)
            z = ce.reshape(bs, d * D)                 # (bs, d*D)

            # Hidden layer
            h_pre = z @ W1 + b1                        # (bs, H)
            h_ln = layer_norm(h_pre, ln_gamma, ln_beta)
            h = np.maximum(h_ln, 0)                    # ReLU
            h_res = h + h_ln                           # residual around LN+ReLU

            # Output
            logits = h_res @ W2 + b2                   # (bs, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(bs), yb] -= 1.0
            grad_logits /= bs

            # Backprop
            g_W2 = h_res.T @ grad_logits + L2 * W2
            g_b2 = grad_logits.sum(axis=0)

            g_h_res = grad_logits @ W2.T
            g_h = g_h_res * (h_ln > 0)                 # ReLU grad
            g_h_ln = g_h + g_h_res                     # residual grad

            # LayerNorm backward
            # y = (x - mu) / sqrt(var+eps) * gamma + beta
            x = h_pre
            mu = x.mean(axis=1, keepdims=True)
            var = x.var(axis=1, keepdims=True)
            inv_std = 1.0 / np.sqrt(var + LN_EPS)
            x_hat = (x - mu) * inv_std

            g_gamma = (g_h_ln * x_hat).sum(axis=0)
            g_beta  = g_h_ln.sum(axis=0)
            g_x_hat = g_h_ln * ln_gamma
            g_var = (g_x_hat * x_hat * -0.5 * inv_std).sum(axis=1, keepdims=True)
            g_mu = (g_x_hat * -inv_std).sum(axis=1, keepdims=True) + g_var * (-2.0 * (x - mu)).mean(axis=1, keepdims=True)
            g_x = g_x_hat * inv_std + g_var * 2.0 * (x - mu) / bs + g_mu / bs

            g_W1 = z.T @ g_x + L2 * W1
            g_b1 = g_x.sum(axis=0)
            g_z = g_x @ W1.T

            g_ce = g_z.reshape(bs, d, D)
            # char_emb and pos_emb gradients
            g_char_emb = np.zeros_like(char_emb)
            g_pos_emb = np.zeros_like(pos_emb)
            # scatter-add for char_emb
            np.add.at(g_char_emb, xb.ravel(), g_ce.reshape(-1, D))
            g_pos_emb += g_ce.sum(axis=0)

            grads = [g_char_emb, g_pos_emb, g_W1, g_b1, g_gamma, g_beta, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x43484152  # 'CHAR'
    header = struct.pack("<5i", magic, d, C, D, H)
    body = (
        char_emb.astype("<f4").tobytes() +
        pos_emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        ln_gamma.astype("<f4").tobytes() +
        ln_beta.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* Position-aware embedding + residual MLP inference.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weight format (little-endian):
 *   uint32 magic=0x43484152, d, C, D, H
 *   float32 char_emb[256*D], pos_emb[d*D], W1[d*D*H], b1[H],
 *           ln_gamma[H], ln_beta[H], W2[H*C], b2[C]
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x43484152) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3], H = hd[4];
    if (d != 16 || C != 65 || D != 32 || H != 128) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * (256L * D + d * D + d * D * H + H + H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *char_emb = p; p += 256 * D;
    const float *pos_emb  = p; p += d * D;
    const float *W1 = p; p += d * D * H;
    const float *b1 = p; p += H;
    const float *ln_gamma = p; p += H;
    const float *ln_beta  = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * D);
    float *h_pre = malloc(sizeof(float) * H);
    float *h_ln = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + positional sum -> z (d*D)
        for (int j = 0; j < d; j++) {
            const float *ce = char_emb + xi[j] * D;
            const float *pe = pos_emb + j * D;
            float *zj = z + j * D;
            for (int v = 0; v < D; v++) zj[v] = ce[v] + pe[v];
        }

        // h_pre = z @ W1 + b1
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * D; v++) sum += z[v] * W1[v * H + u];
            h_pre[u] = sum;
        }

        // LayerNorm
        float mean = 0.0f, var = 0.0f;
        for (int u = 0; u < H; u++) mean += h_pre[u];
        mean /= H;
        for (int u = 0; u < H; u++) {
            float diff = h_pre[u] - mean;
            var += diff * diff;
        }
        var /= H;
        float inv_std = 1.0f / sqrtf(var + 1e-5f);
        for (int u = 0; u < H; u++) {
            h_ln[u] = (h_pre[u] - mean) * inv_std * ln_gamma[u] + ln_beta[u];
            h[u] = h_ln[u] > 0.0f ? h_ln[u] : 0.0f;  // ReLU
        }

        // Residual: h_res = h + h_ln
        // logits = h_res @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) {
                float h_res = h[u] + h_ln[u];
                sum += h_res * W2[u * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) {
            if (logits[c] > best_val) {
                best_val = logits[c];
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```