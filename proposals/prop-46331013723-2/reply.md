```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP). Each of the 16 context positions gets a learned byte embedding (size E), concatenated to 16*E, then a ReLU hidden layer (size H) and a linear output to 65 classes. Embeddings drastically reduce input dimension vs one-hot (4096), allowing a wider hidden layer for the same parameter budget and capturing position-specific byte statistics. If this does not beat label-linear (0.3375) on dev, the task likely has very weak higher-order interactions or the embedding bottleneck loses too much information.
```
```python
"""label-embmlp: embedding + 1-hidden-layer MLP for 16-byte context -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Tunes E in {4,8,16}, H in {32,64,128} on last 20% of train.in (file order), then retrains on all data.
Exports weights: magic 0x454D424D, d=16, E, H, C=65; float32 embed[d][256][E], W1[16*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 100
E_CHOICES = (4, 8, 16)
H_CHOICES = (32, 64, 128)
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def accuracy(logits, y):
    return (logits.argmax(1) == y).mean()

def train_eval(X_tr, y_tr, X_val, y_val, E, H, rng, epochs=MAX_EPOCHS):
    n, d = X_tr.shape
    C = 65
    # embeddings: d x 256 x E
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            emb_x = np.stack([emb[j, xb[:, j]] for j in range(d)], axis=1).reshape(len(yb), -1)  # (B, d*E)
            h = np.maximum(emb_x @ W1 + b1, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # backward
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(0)
            gh = probs @ W2.T * (h > 0)
            gW1 = emb_x.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            # embedding gradients
            gemb = np.zeros_like(emb)
            for j in range(d):
                gj = gh[:, j*E:(j+1)*E]  # (B, E)
                # scatter-add: for each sample, add gj[b] to gemb[j, xb[b,j]]
                np.add.at(gemb[j], xb[:, j], gj)
            grads = [gemb, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        emb_xv = np.stack([emb[j, X_val[:, j]] for j in range(d)], axis=1).reshape(len(y_val), -1)
        hv = np.maximum(emb_xv @ W1 + b1, 0)
        logitsv = hv @ W2 + b2
        val_acc = accuracy(logitsv, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)
    # split last 20% for validation (file order)
    n = len(X)
    val_sz = int(n * VAL_FRAC)
    X_tr, y_tr = X[:-val_sz], y[:-val_sz]
    X_val, y_val = X[-val_sz:], y[-val_sz:]
    # grid search
    best_score = -1.0
    best_cfg = None
    best_params = None
    for E in E_CHOICES:
        for H in H_CHOICES:
            rng_cfg = np.random.default_rng(SEED + E * 1000 + H)
            score, params = train_eval(X_tr, y_tr, X_val, y_val, E, H, rng_cfg, epochs=30)
            if score > best_score:
                best_score = score
                best_cfg = (E, H)
                best_params = params
    print(f"Best cfg: E={best_cfg[0]}, H={best_cfg[1]}, val_acc={best_score:.4f}", file=sys.stderr)
    # retrain on all data with best config
    E, H = best_cfg
    rng_final = np.random.default_rng(SEED + 9999)
    _, final_params = train_eval(X, y, X_val, y_val, E, H, rng_final, epochs=MAX_EPOCHS)
    emb, W1, b1, W2, b2 = final_params
    # pack weights
    magic = 0x454D424D  # 'EMBM'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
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
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic(0x454D424D), d, E, H, C (int32 each), then float32 arrays:
 *   emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // hidden layer: h = ReLU( sum_j emb[j][xi[j]] @ W1[j] + b1 )
        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            const float *w = W1 + (long)j * E * H;
            for (int e_idx = 0; e_idx < E; e_idx++) {
                float ev = e[e_idx];
                if (ev == 0.0f) continue;
                const float *w_col = w + e_idx * H;
                for (int u = 0; u < H; u++) h[u] += ev * w_col[u];
            }
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;
        // output layer
        memcpy(scores, b2, C * sizeof(float));
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += hu * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```