```hypothesis
A tiny character-level CNN (label-charcnn) with embeddings, two dilated conv layers, and global max-pooling captures variable-length n-gram patterns more flexibly than fixed-order Kneser-Ney. The fixed 16-byte context and 65-class output suit a shallow net with ~30k params. If dev accuracy stays below 0.51, the model is too small or the data too limited for neural nets to surpass count-based smoothing.
```

```python
"""label-charcnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256, 32) -> Conv1d(32, 64, k=3, dil=1) -> ReLU
            -> Conv1d(64, 64, k=3, dil=2) -> ReLU -> GlobalMaxPool -> Linear(64, 65)
Training: Adam lr=1e-3, L2=1e-5, batch=128, epochs=200 (early stop on tuning split).
Exported weights: magic, d, D, H, C; then flat arrays in order:
  emb[256*D], W1[H*D*3], b1[H], W2[H*H*3], b2[H], W3[C*H], b3[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 42, 1e-3, 1e-5, 128, 200
D, H = 32, 64  # embedding dim, conv channels
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d(x, W, b, dilation):  # x: (B, L, C_in), W: (C_out, C_in, K)
    B, L, C_in = x.shape
    C_out, _, K = W.shape
    pad = (K - 1) * dilation // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    out = np.zeros((B, L, C_out), np.float32)
    for i in range(L):
        seg = x_pad[:, i:i + (K - 1) * dilation + 1:dilation, :]  # (B, K, C_in)
        out[:, i, :] = seg @ W.transpose(1, 2, 0).reshape(C_in * K, C_out) + b
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, L = X.shape  # L=16

    # split off last 20% for tuning (early stopping)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, tu_idx = idx[:split], idx[split:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_tu, y_tu = X[tu_idx], y[tu_idx]
    n_tr = X_tr.shape[0]

    # parameters
    emb = rng.normal(0, 0.02, (256, D)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (D * 3)), (H, D, 3)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / (H * 3)), (H, H, 3)).astype(np.float32)
    b2 = np.zeros(H, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / H), (C, H)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2, W3, b3]
    names = ["emb", "W1", "b1", "W2", "b2", "W3", "b3"]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        x = emb[Xb]  # (B, L, D)
        x = np.maximum(conv1d(x, W1, b1, 1), 0)
        x = np.maximum(conv1d(x, W2, b2, 2), 0)
        x = x.max(axis=1)  # global max pool (B, H)
        logits = x @ W3.T + b3  # (B, C)
        return logits, x

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        loss = -np.log(np.maximum(probs[np.arange(B), yb] + 1.0, 1e-12)).mean()
        return loss, probs

    best_acc, best_params, patience = 0.0, None, 0
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx_b = order[s:s + BATCH]
            Xb, yb = X_tr[idx_b], y_tr[idx_b]
            logits, h = forward(Xb)
            loss, dlogits = loss_grad(logits, yb)

            # backward
            dW3 = h.T @ dlogits + L2 * W3
            db3 = dlogits.sum(0)
            dh = dlogits @ W3

            # conv2 backward
            dh_relu = dh * (h > 0)
            # we need the pre-pool activations of conv2: shape (B, L, H)
            # recompute conv2 output before pool and ReLU
            x1 = np.maximum(conv1d(emb[Xb], W1, b1, 1), 0)
            x2_pre = conv1d(x1, W2, b2, 2)
            x2 = np.maximum(x2_pre, 0)
            # gradient through max pool
            pool_mask = (x2 == x2.max(axis=1, keepdims=True)).astype(np.float32)
            pool_mask /= pool_mask.sum(axis=1, keepdims=True)  # distribute if multiple max
            dx2 = (dh_relu[:, None, :] * pool_mask).astype(np.float32)
            dx2_relu = dx2 * (x2_pre > 0)

            # conv2 weight grad
            B, L, _ = x1.shape
            dW2 = np.zeros_like(W2)
            db2 = np.zeros_like(b2)
            for i in range(L):
                seg = x1[:, i:i + 5:2, :]  # dilation 2, kernel 3 -> indices i, i+2, i+4
                dW2 += seg.transpose(1, 2, 0).reshape(D * 3, H).T @ dx2_relu[:, i, :]
                db2 += dx2_relu[:, i, :].sum(0)
            dW2 += L2 * W2

            # dx1
            dx1 = np.zeros_like(x1)
            for i in range(L):
                for k in range(3):
                    pos = i + (k - 1) * 2
                    if 0 <= pos < L:
                        dx1[:, pos, :] += dx2_relu[:, i, :] @ W2[:, k*D:(k+1)*D, :].reshape(H, D)

            # conv1 backward
            dx1_relu = dx1 * (x1 > 0)
            x0 = emb[Xb]  # (B, L, D)
            dW1 = np.zeros_like(W1)
            db1 = np.zeros_like(b1)
            for i in range(L):
                seg = x0[:, i-1:i+2, :]  # dilation 1, kernel 3
                # pad manually
                if i == 0:
                    seg = np.pad(seg, ((0,0),(1,0),(0,0)), mode='constant')
                elif i == L-1:
                    seg = np.pad(seg, ((0,0),(0,1),(0,0)), mode='constant')
                dW1 += seg.transpose(1, 2, 0).reshape(D * 3, H).T @ dx1_relu[:, i, :]
                db1 += dx1_relu[:, i, :].sum(0)
            dW1 += L2 * W1

            # embedding grad
            demb = np.zeros_like(emb)
            for i in range(L):
                for k in range(3):
                    pos = i + k - 1
                    if 0 <= pos < L:
                        np.add.at(demb, Xb[:, pos], dx1_relu[:, i, :] @ W1[:, k*D:(k+1)*D, :].reshape(H, D).T)
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2, dW3, db3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # eval on tuning split
        logits_tu, _ = forward(X_tu)
        pred = logits_tu.argmax(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_params, patience = acc, [p.copy() for p in params], 0
        else:
            patience += 1
            if patience >= 10:
                break

    # retrain on full data with best params as init? Just use best_params and do a few more epochs on full.
    # For simplicity, we'll just use best_params and do 10 epochs on full data.
    params = best_params
    emb, W1, b1, W2, b2, W3, b3 = params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(10):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            Xb, yb = X[idx_b], y[idx_b]
            logits, h = forward(Xb)
            loss, dlogits = loss_grad(logits, yb)

            dW3 = h.T @ dlogits + L2 * W3
            db3 = dlogits.sum(0)
            dh = dlogits @ W3

            x1 = np.maximum(conv1d(emb[Xb], W1, b1, 1), 0)
            x2_pre = conv1d(x1, W2, b2, 2)
            x2 = np.maximum(x2_pre, 0)
            pool_mask = (x2 == x2.max(axis=1, keepdims=True)).astype(np.float32)
            pool_mask /= pool_mask.sum(axis=1, keepdims=True)
            dh_relu = dh * (h > 0)
            dx2 = (dh_relu[:, None, :] * pool_mask).astype(np.float32)
            dx2_relu = dx2 * (x2_pre > 0)

            dW2 = np.zeros_like(W2); db2 = np.zeros_like(b2)
            for i in range(L):
                seg = x1[:, i:i+5:2, :]
                dW2 += seg.transpose(1, 2, 0).reshape(D * 3, H).T @ dx2_relu[:, i, :]
                db2 += dx2_relu[:, i, :].sum(0)
            dW2 += L2 * W2

            dx1 = np.zeros_like(x1)
            for i in range(L):
                for k in range(3):
                    pos = i + (k - 1) * 2
                    if 0 <= pos < L:
                        dx1[:, pos, :] += dx2_relu[:, i, :] @ W2[:, k*D:(k+1)*D, :].reshape(H, D)

            dx1_relu = dx1 * (x1 > 0)
            x0 = emb[Xb]
            dW1 = np.zeros_like(W1); db1 = np.zeros_like(b1)
            for i in range(L):
                seg = x0[:, i-1:i+2, :]
                if i == 0:
                    seg = np.pad(seg, ((0,0),(1,0),(0,0)), mode='constant')
                elif i == L-1:
                    seg = np.pad(seg, ((0,0),(0,1),(0,0)), mode='constant')
                dW1 += seg.transpose(1, 2, 0).reshape(D * 3, H).T @ dx1_relu[:, i, :]
                db1 += dx1_relu[:, i, :].sum(0)
            dW1 += L2 * W1

            demb = np.zeros_like(emb)
            for i in range(L):
                for k in range(3):
                    pos = i + k - 1
                    if 0 <= pos < L:
                        np.add.at(demb, Xb[:, pos], dx1_relu[:, i, :] @ W1[:, k*D:(k+1)*D, :].reshape(H, D).T)
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2, dW3, db3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, L, D, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-charcnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x434E4E31), L, D, H, C (int32 each)
 * then float32 arrays: emb[256*D], W1[H*D*3], b1[H], W2[H*H*3], b2[H], W3[C*H], b3[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int L = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (L != 16 || C != 65 || D != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 4 * (256 * D + H * D * 3 + H + H * H * 3 + H + C * H + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * D;
    const float *W1 = p; p += H * D * 3;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * H * 3;
    const float *b2 = p; p += H;
    const float *W3 = p; p += C * H;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(L * D * sizeof(float));
    float *conv1 = malloc(L * H * sizeof(float));
    float *conv2 = malloc(L * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = emb + xi[t] * D;
            memcpy(x_emb + t * D, e, D * sizeof(float));
        }

        // conv1: kernel 3, dilation 1, padding 1
        for (int t = 0; t < L; t++) {
            for (int oc = 0; oc < H; oc++) {
                float sum = b1[oc];
                for (int ic = 0; ic < D; ic++) {
                    for (int k = 0; k < 3; k++) {
                        int pos_in = t + k - 1;
                        float val = (pos_in >= 0 && pos_in < L) ? x_emb[pos_in * D + ic] : 0.0f;
                        sum += val * W1[(oc * D + ic) * 3 + k];
                    }
                }
                conv1[t * H + oc] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // conv2: kernel 3, dilation 2, padding 2
        for (int t = 0; t < L; t++) {
            for (int oc = 0; oc < H; oc++) {
                float sum = b2[oc];
                for (int ic = 0; ic < H; ic++) {
                    for (int k = 0; k < 3; k++) {
                        int pos_in = t + (k - 1) * 2;
                        float val = (pos_in >= 0 && pos_in < L) ? conv1[pos_in * H + ic] : 0.0f;
                        sum += val * W2[(oc * H + ic) * 3 + k];
                    }
                }
                conv2[t * H + oc] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // global max pool
        for (int oc = 0; oc < H; oc++) {
            float m = conv2[oc];
            for (int t = 1; t < L; t++) {
                float v = conv2[t * H + oc];
                if (v > m) m = v;
            }
            pool[oc] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int oc = 0; oc < H; oc++) sum += pool[oc] * W3[c * H + oc];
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