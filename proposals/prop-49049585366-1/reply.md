```hypothesis
Family: label-tinyattn (Tiny Causal Transformer with learned positional embeddings).
Why: A single self-attention layer over the 16-byte context captures flexible, data-dependent interactions between positions, unlike fixed-order n-grams or position-independent MLPs. With 32-dim embeddings and a 128-dim feedforward block, it stays tiny (≈100k params) yet models variable-range dependencies critical for character-level language. Trained with Adam on all 24k sequences, it should surpass label-kn's 0.5157 by learning soft, context-sensitive patterns that Kneser-Ney's fixed discounts cannot. Failure signal: dev accuracy < 0.45 indicates insufficient capacity or optimization.
```

```python
"""Tiny causal Transformer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: token_emb(256,32) + pos_emb(16,32) -> 1 causal self-attn head (32) ->
residual -> FFN(32->128->32, ReLU) -> residual -> last-token projection to 65 classes.
Weights exported as flat float32 arrays in fixed order."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding dimension
H = 128         # feedforward hidden size
HEAD_DIM = 32   # attention head dimension (== E for single head)
BATCH = 64
LR = 3e-4
EPOCHS = 12
SEED = 1
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def causal_mask(L):
    # upper triangle (including diagonal?) -> we want to attend to past only, so mask future (j > i)
    # mask[i,j] = 0 if j <= i else -inf
    m = np.zeros((L, L), dtype=np.float32)
    m[np.triu_indices(L, 1)] = -1e9
    return m

def init_params(rng):
    # token_emb: (256, E)
    token_emb = rng.normal(0, 0.02, (256, E)).astype(np.float32)
    # pos_emb: (16, E)
    pos_emb = rng.normal(0, 0.02, (16, E)).astype(np.float32)
    # attention: combined qkv projection (E, 3*E)
    W_qkv = rng.normal(0, 0.02, (E, 3*E)).astype(np.float32)
    b_qkv = np.zeros(3*E, np.float32)
    # attention output projection (E, E)
    W_out = rng.normal(0, 0.02, (E, E)).astype(np.float32)
    b_out = np.zeros(E, np.float32)
    # FFN
    W1 = rng.normal(0, math.sqrt(2.0/E), (E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, 0.02, (H, E)).astype(np.float32)
    b2 = np.zeros(E, np.float32)
    # output projection (E, 65)
    W_cls = rng.normal(0, 0.02, (E, 65)).astype(np.float32)
    b_cls = np.zeros(65, np.float32)
    return [token_emb, pos_emb, W_qkv, b_qkv, W_out, b_out, W1, b1, W2, b2, W_cls, b_cls]

def forward(params, X, mask):
    # X: (N, 16) uint8
    token_emb, pos_emb, W_qkv, b_qkv, W_out, b_out, W1, b1, W2, b2, W_cls, b_cls = params
    N = X.shape[0]
    # Embedding lookup
    x = token_emb[X] + pos_emb  # (N, 16, E)
    # Self-attention
    qkv = x @ W_qkv + b_qkv  # (N, 16, 3E)
    q, k, v = np.split(qkv, 3, axis=2)  # each (N, 16, E)
    # scores: (N, 16, 16)
    scores = np.matmul(q, k.transpose(0, 2, 1)) / math.sqrt(HEAD_DIM)
    scores += mask
    attn = softmax(scores, axis=2)
    attn_out = np.matmul(attn, v)  # (N, 16, E)
    attn_proj = attn_out @ W_out + b_out
    x = x + attn_proj
    # FFN
    h = np.maximum(0, x @ W1 + b1)  # ReLU
    ffn_out = h @ W2 + b2
    x = x + ffn_out
    # Last token
    last = x[:, -1, :]  # (N, E)
    logits = last @ W_cls + b_cls  # (N, 65)
    return logits, (x, q, k, v, attn, h, last)

def loss_and_grad(params, X, y, mask):
    N = X.shape[0]
    logits, cache = forward(params, X, mask)
    # Cross-entropy
    probs = softmax(logits, axis=1)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # Gradient of loss w.r.t logits
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # Backprop through output projection
    last = cache[-1]
    dW_cls = last.T @ dlogits
    db_cls = dlogits.sum(0)
    dlast = dlogits @ params[10].T  # W_cls.T
    # Backprop through second residual (FFN)
    x_after_attn = cache[0]
    h = cache[-2]
    # d(ffn_out) = dlast
    dW2 = h.T @ dlast
    db2 = dlast.sum(0)
    dh = dlast @ params[8].T  # W2.T
    # ReLU grad
    dh[h <= 0] = 0
    dW1 = x_after_attn.reshape(-1, E).T @ dh.reshape(-1, H)
    db1 = dh.sum(axis=(0,1))
    dx_ffn = dh @ params[6].T  # W1.T
    # First residual: x_after_attn = x + attn_proj
    dx1 = dx_ffn
    d_attn_proj = dx1
    # Backprop through attn_proj
    attn_out = cache[4]
    dW_out = attn_out.reshape(-1, E).T @ d_attn_proj.reshape(-1, E)
    db_out = d_attn_proj.sum(axis=(0,1))
    d_attn_out = d_attn_proj @ params[4].T  # W_out.T
    # Backprop through attention weighted sum
    attn = cache[4]
    v = cache[3]
    d_attn = d_attn_out @ v.transpose(0, 2, 1)
    dv = attn.transpose(0, 2, 1) @ d_attn_out
    # Backprop through softmax
    scores = cache[2]  # we didn't store scores, need to recompute or store
    # For simplicity, recompute scores from q,k
    q, k = cache[1], cache[2]  # wait, cache order: (x, q, k, v, attn, h, last)
    # Actually cache[1]=q, cache[2]=k, cache[3]=v, cache[4]=attn
    scores = np.matmul(q, k.transpose(0, 2, 1)) / math.sqrt(HEAD_DIM)
    scores += mask
    # softmax gradient
    d_scores = attn * (d_attn - (attn * d_attn).sum(axis=2, keepdims=True))
    d_scores /= math.sqrt(HEAD_DIM)
    # Backprop to q and k
    dq = d_scores @ k
    dk = d_scores.transpose(0, 2, 1) @ q
    # Backprop to qkv projection
    dqkv = np.concatenate([dq, dk, dv], axis=2)
    x = cache[0]  # input to attention
    dW_qkv = x.reshape(-1, E).T @ dqkv.reshape(-1, 3*E)
    db_qkv = dqkv.sum(axis=(0,1))
    dx_attn = dqkv @ params[2].T  # W_qkv.T
    # First residual: x = token_emb + pos_emb
    dx_emb = dx1 + dx_attn
    # Embedding gradients (token_emb and pos_emb)
    # token_emb: (256, E), pos_emb: (16, E)
    # We need to scatter-add gradients for each position and token.
    # This is a bit tricky with numpy; we'll use a loop over positions (16) for simplicity.
    N, L, _ = dx_emb.shape
    dtoken_emb = np.zeros_like(params[0])
    dpos_emb = np.zeros_like(params[1])
    for p in range(L):
        tokens = X[:, p]
        np.add.at(dtoken_emb, tokens, dx_emb[:, p, :])
        dpos_emb[p] += dx_emb[:, p, :].sum(axis=0)
    # Collect gradients in same order as params
    grads = [dtoken_emb, dpos_emb, dW_qkv, db_qkv, dW_out, db_out, dW1, db1, dW2, db2, dW_cls, db_cls]
    return loss, grads

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 16 and card["classes"] == 65
    rng = np.random.default_rng(SEED)
    params = init_params(rng)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    mask = causal_mask(16)
    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for step in range(steps_per_epoch):
            idx = order[step*BATCH:(step+1)*BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(params, xb, yb, mask)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g += L2 * p
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights
    # Order: token_emb(256*E), pos_emb(16*E), W_qkv(E*3E), b_qkv(3E), W_out(E*E), b_out(E),
    #        W1(E*H), b1(H), W2(H*E), b2(E), W_cls(E*65), b_cls(65)
    out = struct.pack("<5i", 0x54494E59, 16, E, H, 65)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Tiny causal Transformer inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte (class index 0..64). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    float *ptr = (float *)(hd + 5);
    float *token_emb = ptr; ptr += 256 * E;
    float *pos_emb = ptr; ptr += 16 * E;
    float *W_qkv = ptr; ptr += E * 3*E;
    float *b_qkv = ptr; ptr += 3*E;
    float *W_out = ptr; ptr += E * E;
    float *b_out = ptr; ptr += E;
    float *W1 = ptr; ptr += E * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * E;
    float *b2 = ptr; ptr += E;
    float *W_cls = ptr; ptr += E * C;
    float *b_cls = ptr; ptr += C;
    long expected = 20 + 4L*(256*E + 16*E + E*3*E + 3*E + E*E + E + E*H + H + H*E + E + E*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(16 * E * sizeof(float));
    float *qkv = malloc(16 * 3*E * sizeof(float));
    float *q = malloc(16 * E * sizeof(float));
    float *k = malloc(16 * E * sizeof(float));
    float *v = malloc(16 * E * sizeof(float));
    float *scores = malloc(16 * 16 * sizeof(float));
    float *attn = malloc(16 * 16 * sizeof(float));
    float *attn_out = malloc(16 * E * sizeof(float));
    float *attn_proj = malloc(16 * E * sizeof(float));
    float *h = malloc(16 * H * sizeof(float));
    float *ffn_out = malloc(16 * E * sizeof(float));
    float *last = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if (klen != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, klen); return 3; }
        // Embedding + positional
        for (int p = 0; p < 16; p++) {
            float *dst = x_emb + p * E;
            const float *te = token_emb + xi[p] * E;
            const float *pe = pos_emb + p * E;
            for (int e = 0; e < E; e++) dst[e] = te[e] + pe[e];
        }
        // qkv = x_emb @ W_qkv + b_qkv
        for (int p = 0; p < 16; p++) {
            float *dst = qkv + p * 3*E;
            const float *src = x_emb + p * E;
            for (int j = 0; j < 3*E; j++) {
                float sum = b_qkv[j];
                for (int e = 0; e < E; e++) sum += src[e] * W_qkv[e * 3*E + j];
                dst[j] = sum;
            }
        }
        // Split q,k,v
        for (int p = 0; p < 16; p++) {
            const float *src = qkv + p * 3*E;
            memcpy(q + p*E, src, E*sizeof(float));
            memcpy(k + p*E, src + E, E*sizeof(float));
            memcpy(v + p*E, src + 2*E, E*sizeof(float));
        }
        // Scores = q @ k^T / sqrt(E)
        const float scale = 1.0f / sqrtf((float)E);
        for (int i = 0; i < 16; i++) {
            for (int j = 0; j < 16; j++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) sum += q[i*E+e] * k[j*E+e];
                scores[i*16+j] = sum * scale;
                // Causal mask: j > i -> -inf
                if (j > i) scores[i*16+j] = -1e9f;
            }
        }
        // Softmax per row
        for (int i = 0; i < 16; i++) {
            float maxv = -1e9f;
            for (int j = 0; j < 16; j++) if (scores[i*16+j] > maxv) maxv = scores[i*16+j];
            float sum = 0.0f;
            for (int j = 0; j < 16; j++) {
                float v = expf(scores[i*16+j] - maxv);
                attn[i*16+j] = v;
                sum += v;
            }
            for (int j = 0; j < 16; j++) attn[i*16+j] /= sum;
        }
        // attn_out = attn @ v
        for (int i = 0; i < 16; i++) {
            float *dst = attn_out + i*E;
            memset(dst, 0, E*sizeof(float));
            for (int j = 0; j < 16; j++) {
                float a = attn[i*16+j];
                if (a == 0.0f) continue;
                for (int e = 0; e < E; e++) dst[e] += a * v[j*E+e];
            }
        }
        // attn_proj = attn_out @ W_out + b_out
        for (int i = 0; i < 16; i++) {
            float *dst = attn_proj + i*E;
            const float *src = attn_out + i*E;
            for (int e = 0; e < E; e++) {
                float sum = b_out[e];
                for (int f = 0; f < E; f++) sum += src[f] * W_out[f*E+e];
                dst[e] = sum;
            }
        }
        // Residual 1: x_emb += attn_proj
        for (int i = 0; i < 16; i++)
            for (int e = 0; e < E; e++)
                x_emb[i*E+e] += attn_proj[i*E+e];
        // FFN: h = ReLU(x_emb @ W1 + b1)
        for (int i = 0; i < 16; i++) {
            float *dst = h + i*H;
            const float *src = x_emb + i*E;
            for (int j = 0; j < H; j++) {
                float sum = b1[j];
                for (int e = 0; e < E; e++) sum += src[e] * W1[e*H+j];
                dst[j] = sum > 0 ? sum : 0;
            }
        }
        // ffn_out = h @ W2 + b2
        for (int i = 0; i < 16; i++) {
            float *dst = ffn_out + i*E;
            const float *src = h + i*H;
            for (int e = 0; e < E; e++) {
                float sum = b2[e];
                for (int j = 0; j < H; j++) sum += src[j] * W2[j*E+e];
                dst[e] = sum;
            }
        }
        // Residual 2
        for (int i = 0; i < 16; i++)
            for (int e = 0; e < E; e++)
                x_emb[i*E+e] += ffn_out[i*E+e];
        // Last token
        memcpy(last, x_emb + 15*E, E*sizeof(float));
        // Logits
        for (int c = 0; c < C; c++) {
            float sum = b_cls[c];
            for (int e = 0; e < E; e++) sum += last[e] * W_cls[e*C+c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```