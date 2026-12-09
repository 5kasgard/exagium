```hypothesis
We propose label-attn: a tiny attention model that learns 256 byte embeddings (dim E), adds 16 positional embeddings, computes a learned-query attention over the 16 context positions, and passes the context vector through a one-hidden-layer ReLU MLP to 65 classes. The attention mechanism lets the model weigh context positions dynamically, capturing pairwise interactions that fixed n-grams miss. If dev accuracy does not exceed 0.5157 (Kneser-Ney) or inference cost exceeds label-linear by >3×, the hypothesis fails.
```

```python
"""label-attn: attention over 16-byte context with byte embeddings and a small MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Weights format (little-endian):
  magic uint32 = 0x4154544E ('ATTN')
  E uint16, H uint16, C uint16 (C=65), _ uint16 (padding)
  byte_emb [256*E] float32
  pos_emb  [16*E]  float32
  query    [E]     float32
  W1       [E*H]   float32
  b1       [H]     float32
  W2       [H*C]   float32
  b2       [C]     float32
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
# Hyperparameter grid for tuning split (last 20% of train.in)
E_CHOICES = [32, 64]
H_CHOICES = [64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_data(X, y, val_frac=0.2):
    n = X.shape[0]
    val_n = int(n * val_frac)
    return X[:-val_n], y[:-val_n], X[-val_n:], y[-val_n:]

def init_params(E, H, C, rng):
    byte_emb = rng.normal(0, 0.02, (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 0.02, (16, E)).astype(np.float32)
    query    = rng.normal(0, 0.02, (E,)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / E), (E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return byte_emb, pos_emb, query, W1, b1, W2, b2

def forward(X, byte_emb, pos_emb, query, W1, b1, W2, b2):
    # X: (N, 16) uint8
    N = X.shape[0]
    # Embeddings: (N, 16, E)
    emb = byte_emb[X] + pos_emb  # broadcasting
    # Attention scores: (N, 16)
    scores = np.einsum('nle,e->nl', emb, query) / math.sqrt(emb.shape[2])
    scores -= scores.max(axis=1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=1, keepdims=True)
    # Context vector: (N, E)
    ctx = np.einsum('nl,nle->ne', attn, emb)
    # MLP
    h = np.maximum(ctx @ W1 + b1, 0)
    logits = h @ W2 + b2
    return logits, attn, ctx, h

def loss_and_grad(X, y, params):
    byte_emb, pos_emb, query, W1, b1, W2, b2 = params
    N = X.shape[0]
    logits, attn, ctx, h = forward(X, byte_emb, pos_emb, query, W1, b1, W2, b2)
    # Softmax cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    # Gradient on logits
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # Backprop through MLP
    dW2 = h.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ W2.T
    dh[h <= 0] = 0.0
    dW1 = ctx.T @ dh + L2 * W1
    db1 = dh.sum(axis=0)
    dctx = dh @ W1.T
    # Backprop through attention
    # dctx: (N, E)
    # attn: (N, 16), emb: (N, 16, E)
    # ctx = sum_nl attn[n,l] * emb[n,l]
    demb = attn[:, :, None] * dctx[:, None, :]  # (N,16,E)
    # dattn = sum_e dctx[n,e] * emb[n,l,e]
    dattn = np.einsum('ne,nle->nl', dctx, emb)
    # Softmax gradient on scores
    dscores = attn * (dattn - (attn * dattn).sum(axis=1, keepdims=True))
    # scores = (emb * query).sum(axis=2) / sqrt(E)
    dquery = np.einsum('nl,nle->e', dscores, emb) / math.sqrt(emb.shape[2])
    demb += dscores[:, :, None] * query[None, None, :] / math.sqrt(emb.shape[2])
    # demb = d_byte_emb + d_pos_emb
    # Accumulate byte_emb gradients
    dbyte_emb = np.zeros_like(byte_emb)
    np.add.at(dbyte_emb, X, demb)
    dpos_emb = demb.sum(axis=0)
    # Regularization
    dbyte_emb += L2 * byte_emb
    dpos_emb  += L2 * pos_emb
    dquery    += L2 * query
    return loss, (dbyte_emb, dpos_emb, dquery, dW1, db1, dW2, db2)

def adam_step(params, grads, state, t, lr=LR):
    new_params = []
    for p, g, (m, v) in zip(params, grads, state):
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
    return new_params

def evaluate(X, y, params):
    logits, _, _, _ = forward(X, *params)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(Xtr, ytr, Xval, yval, E, H, C, rng, epochs=MAX_EPOCHS):
    params = init_params(E, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xtr.shape[0]
    best_val, best_params = -1, None
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xtr[idx], ytr[idx]
            loss, grads = loss_and_grad(Xb, yb, params)
            t += 1
            params = adam_step(params, grads, state, t)
        val_acc = evaluate(Xval, yval, params)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # Split for tuning (last 20% in file order)
    Xtr, ytr, Xval, yval = split_data(X, y, 0.2)
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1
    best_E, best_H = 0, 0
    for E in E_CHOICES:
        for H in H_CHOICES:
            params, val_acc = train_model(Xtr, ytr, Xval, yval, E, H, C, rng)
            print(f"E={E} H={H} val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_score:
                best_score = val_acc
                best_E, best_H = E, H
                best_params = params
    print(f"Chosen: E={best_E} H={best_H} val_acc={best_score:.4f}", file=sys.stderr)
    # Retrain on all data with chosen hyperparameters
    rng = np.random.default_rng(SEED)
    params, _ = train_model(X, y, X[:1], y[:1], best_E, best_H, C, rng)  # dummy val
    byte_emb, pos_emb, query, W1, b1, W2, b2 = params
    # Write weights
    magic = 0x4154544E
    header = struct.pack("<IHHHH", magic, best_E, best_H, C, 0)
    out = header
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += query.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-attn inference: ./infer weights.bin in.rec N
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 10) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x4154544E) { fprintf(stderr, "bad magic\n"); return 3; }
    uint16_t E = wb[4] | wb[5]<<8;
    uint16_t H = wb[6] | wb[7]<<8;
    uint16_t C = wb[8] | wb[9]<<8;
    if (C != 65) { fprintf(stderr, "unexpected classes %d\n", C); return 3; }
    size_t expected = 10
        + 256 * E * 4
        + 16 * E * 4
        + E * 4
        + E * H * 4
        + H * 4
        + H * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *byte_emb = (const float *)(wb + 10);
    const float *pos_emb  = byte_emb + 256 * E;
    const float *query    = pos_emb + 16 * E;
    const float *W1       = query + E;
    const float *b1       = W1 + E * H;
    const float *W2       = b1 + H;
    const float *b2       = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(16 * E * sizeof(float));
    float *ctx = malloc(E * sizeof(float));
    float *h   = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *scores = malloc(16 * sizeof(float));
    float *attn = malloc(16 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        // emb[l] = byte_emb[xi[l]] + pos_emb[l]
        for (int l = 0; l < 16; l++) {
            const float *be = byte_emb + xi[l] * E;
            const float *pe = pos_emb + l * E;
            float *el = emb + l * E;
            for (int e = 0; e < E; e++) el[e] = be[e] + pe[e];
        }
        // Attention scores
        float max_score = -1e30f;
        for (int l = 0; l < 16; l++) {
            float sum = 0.0f;
            for (int e = 0; e < E; e++) sum += emb[l*E + e] * query[e];
            scores[l] = sum / sqrtf((float)E);
            if (scores[l] > max_score) max_score = scores[l];
        }
        // Softmax
        float sum_exp = 0.0f;
        for (int l = 0; l < 16; l++) {
            attn[l] = expf(scores[l] - max_score);
            sum_exp += attn[l];
        }
        for (int l = 0; l < 16; l++) attn[l] /= sum_exp;
        // Context vector
        for (int e = 0; e < E; e++) ctx[e] = 0.0f;
        for (int l = 0; l < 16; l++) {
            float w = attn[l];
            for (int e = 0; e < E; e++) ctx[e] += w * emb[l*E + e];
        }
        // Hidden layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += ctx[e] * W1[e*H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u*C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```