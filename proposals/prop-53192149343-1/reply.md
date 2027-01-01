```hypothesis
We propose a "label-attn" family: a single-head attention model over the 16-byte context. It learns byte embeddings and attends to relevant context positions, then predicts the next character via a small MLP. This should capture long-range dependencies better than n-grams and beat label-kn (0.5157) on dev accuracy. If it fails to exceed 0.51 or is much slower than 200k Ir/item, the hypothesis is wrong.
```
```python
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split, then fixed)
D = 64          # embedding dimension
H = 128         # MLP hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x4154544E  # "ATTN"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    p = softmax(logits)
    p[np.arange(len(y)), y] -= 1.0
    return p / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    query = (rng.uniform(-1, 1, D) * math.sqrt(6.0 / D)).astype(np.float32)
    key_proj = (rng.uniform(-1, 1, (D, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    value_proj = (rng.uniform(-1, 1, (D, D)) * math.sqrt(6.0 / D)).astype(np.float32)
    mlp1_w = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    mlp1_b = np.zeros(H, np.float32)
    mlp2_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    mlp2_b = np.zeros(C, np.float32)

    params = [emb, query, key_proj, value_proj, mlp1_w, mlp1_b, mlp2_w, mlp2_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 16)
            yy = y[idx]         # (B,)

            # forward
            e = emb[x]          # (B, 16, D)
            keys = e @ key_proj         # (B, 16, D)
            vals = e @ value_proj       # (B, 16, D)
            # scores = (keys * query).sum(-1)  # (B, 16)
            scores = np.einsum('bld,d->bl', keys, query)
            attn = softmax(scores)        # (B, 16)
            ctx = (attn[:, :, None] * vals).sum(axis=1)  # (B, D)
            hidden = np.maximum(ctx @ mlp1_w + mlp1_b, 0)  # (B, H)
            logits = hidden @ mlp2_w + mlp2_b              # (B, C)

            # gradient
            g_logits = cross_entropy_grad(logits, yy)      # (B, C)
            g_mlp2_w = hidden.T @ g_logits + L2 * mlp2_w
            g_mlp2_b = g_logits.sum(0)
            g_hidden = g_logits @ mlp2_w.T                 # (B, H)
            g_hidden[hidden <= 0] = 0
            g_mlp1_w = ctx.T @ g_hidden + L2 * mlp1_w
            g_mlp1_b = g_hidden.sum(0)
            g_ctx = g_hidden @ mlp1_w.T                    # (B, D)
            g_attn = np.einsum('bl,bld->bl', g_ctx, vals)  # (B, 16)
            # softmax gradient
            g_scores = attn * (g_attn - (attn * g_attn).sum(axis=1, keepdims=True))  # (B, 16)
            g_keys = g_scores[:, :, None] * query[None, None, :]  # (B, 16, D)
            g_query = (g_scores[:, :, None] * keys).sum(axis=(0,1))  # (D,)
            g_vals = attn[:, :, None] * g_ctx[:, None, :]  # (B, 16, D)
            g_e = g_keys @ key_proj.T + g_vals @ value_proj.T  # (B, 16, D)
            g_key_proj = np.einsum('bld,ble->de', e, g_keys) + L2 * key_proj
            g_value_proj = np.einsum('bld,ble->de', e, g_vals) + L2 * value_proj
            # embedding gradient: scatter-add
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, x.ravel(), g_e.ravel())
            g_emb += L2 * emb

            grads = [g_emb, g_query, g_key_proj, g_value_proj, g_mlp1_w, g_mlp1_b, g_mlp2_w, g_mlp2_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # order: emb, query, key_proj, value_proj, mlp1_w, mlp1_b, mlp2_w, mlp2_b
    total_params = (256*D + D + D*D + D*D + D*H + H + H*C + C)
    expected = 16 + 4 * total_params
    out = struct.pack("<4i", MAGIC, D, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    if len(out) != expected:
        print(f"weight size mismatch: {len(out)} != {expected}", file=sys.stderr)
        sys.exit(1)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Single-head attention model for next-character prediction.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 16 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long total_params = 256L*D + D + D*D + D*D + D*H + H + H*C + C;
    if (nw != 16 + 4*total_params) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += 256*D;
    const float *query = p; p += D;
    const float *key_proj = p; p += D*D;
    const float *value_proj = p; p += D*D;
    const float *mlp1_w = p; p += D*H;
    const float *mlp1_b = p; p += H;
    const float *mlp2_w = p; p += H*C;
    const float *mlp2_b = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *keys = malloc(16 * D * sizeof(float));
    float *vals = malloc(16 * D * sizeof(float));
    float *scores = malloc(16 * sizeof(float));
    float *attn = malloc(16 * sizeof(float));
    float *ctx = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // embeddings: e[b][d] = emb[xi[b]][d]
        float e[16][64]; // D <= 64? we allocated keys/vals for max D, but D is fixed at 64.
        for (int b = 0; b < 16; b++) {
            const float *row = emb + xi[b] * D;
            for (int d = 0; d < D; d++) e[b][d] = row[d];
        }

        // keys = e @ key_proj, vals = e @ value_proj
        for (int b = 0; b < 16; b++) {
            for (int d = 0; d < D; d++) {
                float sum_k = 0, sum_v = 0;
                for (int k = 0; k < D; k++) {
                    sum_k += e[b][k] * key_proj[k * D + d];
                    sum_v += e[b][k] * value_proj[k * D + d];
                }
                keys[b * D + d] = sum_k;
                vals[b * D + d] = sum_v;
            }
        }

        // scores = keys * query
        for (int b = 0; b < 16; b++) {
            float s = 0;
            for (int d = 0; d < D; d++) s += keys[b * D + d] * query[d];
            scores[b] = s;
        }

        // softmax
        float max_s = scores[0];
        for (int b = 1; b < 16; b++) if (scores[b] > max_s) max_s = scores[b];
        float sum_exp = 0;
        for (int b = 0; b < 16; b++) {
            attn[b] = expf(scores[b] - max_s);
            sum_exp += attn[b];
        }
        for (int b = 0; b < 16; b++) attn[b] /= sum_exp;

        // context = sum_b attn[b] * vals[b]
        for (int d = 0; d < D; d++) {
            float c = 0;
            for (int b = 0; b < 16; b++) c += attn[b] * vals[b * D + d];
            ctx[d] = c;
        }

        // hidden = relu(ctx @ mlp1_w + mlp1_b)
        for (int h = 0; h < H; h++) {
            float v = mlp1_b[h];
            for (int d = 0; d < D; d++) v += ctx[d] * mlp1_w[d * H + h];
            hidden[h] = v > 0 ? v : 0;
        }

        // logits = hidden @ mlp2_w + mlp2_b
        for (int c = 0; c < C; c++) {
            float v = mlp2_b[c];
            for (int h = 0; h < H; h++) v += hidden[h] * mlp2_w[h * C + c];
            logits[c] = v;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(keys); free(vals); free(scores); free(attn); free(ctx); free(hidden); free(logits);
    return 0;
}
```