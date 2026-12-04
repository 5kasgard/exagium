```hypothesis
Family: label-suffixmlp (Suffix Embedding MLP with Learned Backoff)
Why: Kneser-Ney excels by backing off to shorter suffixes with interpolation weights. This model learns continuous suffix embeddings (sum of char embeddings for last L chars, L=1..8), passes each through a small MLP to predict next-char logits, and uses a context-dependent gating network to interpolate them — a differentiable analog of Kneser-Ney backoff that generalizes via embeddings.
Failure signal: Dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
"""label-suffixmlp: Suffix Embedding MLP with Learned Backoff.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: char embeddings (256×E); for each suffix len L=1..Lmax, sum last L embeddings → MLP_L → logits_L (E→H→C).
Gating: sum of all 16 embeddings → MLP_g → weights over Lmax (E→H→Lmax, softmax).
Final logits = Σ_L gate_L * logits_L. Trained with Adam, cross-entropy.
Exported: magic 0x5355464D, d, E, Lmax, H, C; float32 arrays in order.
"""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dim
H = 64          # hidden dim
LMAX = 8        # max suffix length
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


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_grad(logits, y):
    """Return dL/dlogits for cross-entropy, shape (batch, C)."""
    p = softmax(logits)
    p[np.arange(len(y)), y] -= 1.0
    return p / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    assert d == 16 and C == 65 and LMAX <= d

    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)

    # Suffix MLPs: for each L in 1..LMAX, W1_L[E,H], b1_L[H], W2_L[H,C], b2_L[C]
    W1_suf = (rng.uniform(-1, 1, (LMAX, E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1_suf = np.zeros((LMAX, H), np.float32)
    W2_suf = (rng.uniform(-1, 1, (LMAX, H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2_suf = np.zeros((LMAX, C), np.float32)

    # Gating MLP: Wg1[E,H], bg1[H], Wg2[H,LMAX], bg2[LMAX]
    Wg1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    bg1 = np.zeros(H, np.float32)
    Wg2 = (rng.uniform(-1, 1, (H, LMAX)) * math.sqrt(6.0 / H)).astype(np.float32)
    bg2 = np.zeros(LMAX, np.float32)

    params = [emb, W1_suf, b1_suf, W2_suf, b2_suf, Wg1, bg1, Wg2, bg2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute suffix indices for each position
    # For each L, the indices of the last L positions: [d-L, ..., d-1]
    suf_idx = [np.arange(d - L, d) for L in range(1, LMAX + 1)]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yy = y[idx]                # (B,)
            B = xb.shape[0]

            # Embeddings for all positions: (B, 16, E)
            x_emb = emb[xb]            # fancy indexing

            # Suffix embeddings: sum over last L positions
            # suf_emb[L] shape (B, E)
            suf_emb = np.stack([x_emb[:, idxs, :].sum(axis=1) for idxs in suf_idx], axis=1)  # (B, LMAX, E)

            # Suffix logits
            h_suf = np.maximum(suf_emb @ W1_suf + b1_suf, 0)          # (B, LMAX, H)
            logits_suf = h_suf @ W2_suf + b2_suf                      # (B, LMAX, C)

            # Gating
            ctx_emb = x_emb.sum(axis=1)                               # (B, E)
            h_g = np.maximum(ctx_emb @ Wg1 + bg1, 0)                  # (B, H)
            gate_logits = h_g @ Wg2 + bg2                             # (B, LMAX)
            gate = softmax(gate_logits)                               # (B, LMAX)

            # Combined logits
            logits = np.sum(gate[:, :, None] * logits_suf, axis=1)    # (B, C)

            # Gradients
            g_logits = cross_entropy_grad(logits, yy)                 # (B, C)

            # Gate gradients
            g_gate = np.sum(g_logits[:, None, :] * logits_suf, axis=2)  # (B, LMAX)
            # softmax grad: g_gate * (I - gate^T) -> g_gate - gate * sum(g_gate)
            g_gate = g_gate - gate * g_gate.sum(axis=1, keepdims=True)  # (B, LMAX)

            # Gating MLP grads
            g_Wg2 = h_g.T @ g_gate                                    # (H, LMAX)
            g_bg2 = g_gate.sum(axis=0)                                # (LMAX,)
            g_h_g = g_gate @ Wg2.T                                    # (B, H)
            g_h_g *= (h_g > 0)                                        # ReLU
            g_Wg1 = ctx_emb.T @ g_h_g                                 # (E, H)
            g_bg1 = g_h_g.sum(axis=0)                                 # (H,)
            g_ctx_emb = g_h_g @ Wg1.T                                 # (B, E)

            # Suffix MLP grads
            g_logits_suf = gate[:, :, None] * g_logits[:, None, :]    # (B, LMAX, C)
            g_W2_suf = np.transpose(h_suf, (1, 0, 2)) @ g_logits_suf  # (LMAX, H, C)
            g_b2_suf = g_logits_suf.sum(axis=0)                       # (LMAX, C)
            g_h_suf = g_logits_suf @ np.transpose(W2_suf, (0, 2, 1))  # (B, LMAX, H)
            g_h_suf *= (h_suf > 0)                                    # ReLU
            g_W1_suf = np.zeros((LMAX, E, H), np.float32)
            g_b1_suf = np.zeros((LMAX, H), np.float32)
            g_suf_emb = np.zeros((B, LMAX, E), np.float32)
            for L in range(LMAX):
                g_W1_suf[L] = suf_emb[:, L, :].T @ g_h_suf[:, L, :]   # (E, H)
                g_b1_suf[L] = g_h_suf[:, L, :].sum(axis=0)            # (H,)
                g_suf_emb[:, L, :] = g_h_suf[:, L, :] @ W1_suf[L].T   # (B, E)

            # Embedding gradients: scatter-add from suffix embeddings and context
            g_emb = np.zeros((256, E), np.float32)
            # From context embedding (sum of all 16 positions)
            np.add.at(g_emb, xb.ravel(), np.repeat(g_ctx_emb, 16, axis=0))
            # From suffix embeddings: each suffix sum contributes to its positions
            for L in range(LMAX):
                idxs = suf_idx[L]
                for pos in idxs:
                    np.add.at(g_emb, xb[:, pos], g_suf_emb[:, L, :])

            # L2 regularization
            g_emb += L2 * emb
            g_W1_suf += L2 * W1_suf
            g_W2_suf += L2 * W2_suf
            g_Wg1 += L2 * Wg1
            g_Wg2 += L2 * Wg2

            # Adam update
            grads = [g_emb, g_W1_suf, g_b1_suf, g_W2_suf, g_b2_suf, g_Wg1, g_bg1, g_Wg2, g_bg2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic, d, E, LMAX, H, C
    header = struct.pack("<6i", 0x5355464D, d, E, LMAX, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1_suf.astype("<f4").tobytes()
    out += b1_suf.astype("<f4").tobytes()
    out += W2_suf.astype("<f4").tobytes()
    out += b2_suf.astype("<f4").tobytes()
    out += Wg1.astype("<f4").tobytes()
    out += bg1.astype("<f4").tobytes()
    out += Wg2.astype("<f4").tobytes()
    out += bg2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-suffixmlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index per record.
 * Weights format: magic 0x5355464D, d, E, LMAX, H, C (int32 each), then float32 arrays:
 * emb[256*E], W1_suf[LMAX*E*H], b1_suf[LMAX*H], W2_suf[LMAX*H*C], b2_suf[LMAX*C],
 * Wg1[E*H], bg1[H], Wg2[H*LMAX], bg2[LMAX].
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

static void softmax(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x5355464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], LMAX = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || C != 65 || LMAX > d || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected weight size
    long expect = 24
        + 4L * 256 * E
        + 4L * LMAX * E * H
        + 4L * LMAX * H
        + 4L * LMAX * H * C
        + 4L * LMAX * C
        + 4L * E * H
        + 4L * H
        + 4L * H * LMAX
        + 4L * LMAX;
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *W1_suf = p; p += LMAX * E * H;
    const float *b1_suf = p; p += LMAX * H;
    const float *W2_suf = p; p += LMAX * H * C;
    const float *b2_suf = p; p += LMAX * C;
    const float *Wg1 = p; p += E * H;
    const float *bg1 = p; p += H;
    const float *Wg2 = p; p += H * LMAX;
    const float *bg2 = p; p += LMAX;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc(sizeof(float) * d * E);      // 16 * E
    float *suf_emb = malloc(sizeof(float) * LMAX * E); // LMAX * E
    float *h_suf = malloc(sizeof(float) * LMAX * H);   // LMAX * H
    float *logits_suf = malloc(sizeof(float) * LMAX * C);
    float *ctx_emb = malloc(sizeof(float) * E);
    float *h_g = malloc(sizeof(float) * H);
    float *gate_logits = malloc(sizeof(float) * LMAX);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed all 16 positions
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            float *dst = x_emb + j * E;
            memcpy(dst, e, E * sizeof(float));
        }

        // Context embedding: sum of all positions
        memset(ctx_emb, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *src = x_emb + j * E;
            for (int e = 0; e < E; e++) ctx_emb[e] += src[e];
        }

        // Suffix embeddings: sum of last L positions for L=1..LMAX
        for (int L = 0; L < LMAX; L++) {
            float *dst = suf_emb + L * E;
            memset(dst, 0, E * sizeof(float));
            for (int j = d - (L + 1); j < d; j++) {
                const float *src = x_emb + j * E;
                for (int e = 0; e < E; e++) dst[e] += src[e];
            }
        }

        // Suffix MLPs: logits_suf[L] = ReLU(suf_emb[L] @ W1_suf[L] + b1_suf[L]) @ W2_suf[L] + b2_suf[L]
        for (int L = 0; L < LMAX; L++) {
            const float *W1 = W1_suf + L * E * H;
            const float *b1 = b1_suf + L * H;
            float *h = h_suf + L * H;
            // h = ReLU(suf_emb @ W1 + b1)
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                const float *suf = suf_emb + L * E;
                for (int e = 0; e < E; e++) sum += suf[e] * W1[e * H + u];
                h[u] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = h @ W2 + b2
            const float *W2 = W2_suf + L * H * C;
            const float *b2 = b2_suf + L * C;
            float *lg = logits_suf + L * C;
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += h[u] * W2[u * C + c];
                lg[c] = sum;
            }
        }

        // Gating network: gate = softmax(ReLU(ctx_emb @ Wg1 + bg1) @ Wg2 + bg2)
        for (int u = 0; u < H; u++) {
            float sum = bg1[u];
            for (int e = 0; e < E; e++) sum += ctx_emb[e] * Wg1[e * H + u];
            h_g[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int L = 0; L < LMAX; L++) {
            float sum = bg2[L];
            for (int u = 0; u < H; u++) sum += h_g[u] * Wg2[u * LMAX + L];
            gate_logits[L] = sum;
        }
        softmax(gate_logits, LMAX);

        // Combined logits: sum_L gate[L] * logits_suf[L]
        memset(logits, 0, C * sizeof(float));
        for (int L = 0; L < LMAX; L++) {
            float g = gate_logits[L];
            const float *lg = logits_suf + L * C;
            for (int c = 0; c < C; c++) logits[c] += g * lg[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(suf_emb); free(h_suf); free(logits_suf);
    free(ctx_emb); free(h_g); free(gate_logits); free(logits);
    return 0;
}
```