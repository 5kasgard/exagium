```hypothesis
Family: label-emb-mlp (shared byte embeddings + positional offsets + 2-layer MLP).
Why: Tinyshakespeare has strong local character statistics (like n-grams) but also longer-range syntactic patterns. A shared 256×E embedding learns byte similarities (e.g., vowels cluster), positional offsets capture position-specific priors (e.g., newline often at start), and a two-layer ReLU MLP on the concatenated 16×E vector models non-linear interactions. This is far more parameter-efficient than one-hot linear (label-linear) and should generalize better than Kneser-Ney on 24k examples. If dev accuracy ≤ 0.52, the embedding+MLP approach fails to beat KN.
```

```python
"""label-emb-mlp: shared byte embeddings + positional offsets + 2-layer ReLU MLP.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

# Tuning grid (small to fit 20 min)
EMB_SIZES = [32, 48]
HIDDEN_SIZES = [128, 192]
LR_GRID = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_TUNE = 8
MAX_EPOCHS_FULL = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, val_X, val_y, d, C, E, H, lr, epochs, rng):
    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    pos = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / d)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d*E, H)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, pos, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            emb_x = emb[xb] + pos[None, :, :]  # (B, d, E)
            flat = emb_x.reshape(len(xb), -1)  # (B, d*E)
            h = np.maximum(flat @ W1 + b1, 0)
            logits = h @ W2 + b2
            # loss gradient (cross-entropy)
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T * (h > 0)
            gW1 = flat.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            gflat = gh @ W1.T
            gemb_x = gflat.reshape(len(xb), d, E)
            gemb = np.zeros_like(emb)
            gpos = np.zeros_like(pos)
            for j in range(d):
                gpos[j] = gemb_x[:, j].sum(0)
                np.add.at(gemb, xb[:, j], gemb_x[:, j])
            gemb += L2 * emb
            gpos += L2 * pos
            grads = [gemb, gpos, gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # validation accuracy
    emb_x = emb[val_X] + pos[None, :, :]
    flat = emb_x.reshape(len(val_X), -1)
    h = np.maximum(flat @ W1 + b1, 0)
    logits = h @ W2 + b2
    return accuracy(logits, val_y), params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]
    n = X.shape[0]
    split = n - n // 5  # last 20% for tuning
    tr_X, val_X = X[:split], X[split:]
    tr_y, val_y = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for E in EMB_SIZES:
        for H in HIDDEN_SIZES:
            for lr in LR_GRID:
                acc, params = train_model(tr_X, tr_y, val_X, val_y, d, C, E, H, lr, MAX_EPOCHS_TUNE, rng)
                if acc > best_acc:
                    best_acc, best_cfg, best_params = acc, (E, H, lr), params
    # Retrain on full data with best config
    E, H, lr = best_cfg
    rng = np.random.default_rng(SEED)  # reset for reproducibility
    _, final_params = train_model(X, y, X[:1], y[:1], d, C, E, H, lr, MAX_EPOCHS_FULL, rng)
    emb, pos, W1, b1, W2, b2 = final_params
    # Write weights.bin
    # Format: magic, d, E, H, C, then embeddings (256*E), pos (d*E), W1 (d*E*H), b1 (H), W2 (H*C), b2 (C) all float32 little-endian
    magic = 0x454D424D  # 'EMBM'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += pos.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || E < 1 || H < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *pos_emb = emb + 256 * E;
    const float *W1 = pos_emb + d * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concat embeddings + positional offsets
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            const float *p = pos_emb + (long)j * E;
            float *out = concat + (long)j * E;
            for (int kk = 0; kk < E; kk++) out[kk] = e[kk] + p[kk];
        }
        // hidden layer: ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h * d * E;
            for (int kk = 0; kk < d * E; kk++) sum += concat[kk] * w[kk];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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