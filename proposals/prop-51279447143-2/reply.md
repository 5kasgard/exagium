```hypothesis
Family: label-cnn1d (1D CNN with shared embedding, global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional kernel can detect better than a linear per-position model. Shared embedding reduces parameters and adds translation invariance.  
Failure sign: Dev accuracy <= label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with shared embedding, ReLU conv, global max pooling, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses tuning split (last 20% of train.in) for LR search."""
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 4
FILTERS = 8
KERNEL = 3
BATCH = 64
EPOCHS = 50
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2 = 1e-4
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]
    val_n = int(n * VAL_FRAC)
    train_n = n - val_n
    rng = np.random.default_rng(SEED)

    # split: first 80% train, last 20% val (file order)
    X_train, y_train = X_bytes[:train_n], y[:train_n]
    X_val, y_val = X_bytes[train_n:], y[train_n:]

    best_lr = LR_CANDIDATES[0]
    best_acc = -1.0
    for lr in LR_CANDIDATES:
        # init
        emb = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
        conv_w = (rng.uniform(-1, 1, (FILTERS, EMBED_DIM, KERNEL)) * math.sqrt(6.0 / (EMBED_DIM * KERNEL))).astype(np.float32)
        conv_b = np.zeros(FILTERS, np.float32)
        lin_w = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
        lin_b = np.zeros(C, np.float32)
        params = [emb, conv_w, conv_b, lin_w, lin_b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        def forward(X, training=True):
            n_loc = X.shape[0]
            # embed: (n, d, E)
            emb_seq = emb[X]  # (n, d, E)
            # conv1d padding=1
            pad = KERNEL // 2
            emb_pad = np.pad(emb_seq, ((0,0),(pad,pad),(0,0)), mode='constant')
            conv_out = np.zeros((n_loc, d, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, :, f] += emb_pad[:, k:k+d, :] @ conv_w[f, :, k].T
            conv_out += conv_b
            np.maximum(conv_out, 0, out=conv_out)  # ReLU
            # global max pool
            pooled = conv_out.max(axis=1)  # (n, FILTERS)
            # linear
            logits = pooled @ lin_w.T + lin_b
            return logits, pooled, conv_out, emb_seq

        def loss_grad(logits, y):
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(y)), y] -= 1.0
            probs /= len(y)
            return probs.astype(np.float32)

        for _ in range(EPOCHS):
            order = rng.permutation(train_n)
            for s in range(0, train_n, BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X_train[idx], y_train[idx]
                logits, pooled, conv_out, emb_seq = forward(Xb)
                g = loss_grad(logits, yb)
                # lin grad
                grad_lin_w = g.T @ pooled + L2 * lin_w
                grad_lin_b = g.sum(0)
                # pooled grad
                g_pooled = g @ lin_w
                # conv_out grad (max pool backprop)
                g_conv = np.zeros_like(conv_out)
                max_idx = conv_out.argmax(axis=1)
                for i in range(len(yb)):
                    for f in range(FILTERS):
                        g_conv[i, max_idx[i, f], f] = g_pooled[i, f]
                # ReLU grad
                g_conv[conv_out <= 0] = 0
                # conv_w, conv_b grad
                grad_conv_w = np.zeros_like(conv_w)
                grad_conv_b = g_conv.sum(axis=(0,1))
                emb_pad = np.pad(emb_seq, ((0,0),(pad,pad),(0,0)), mode='constant')
                for f in range(FILTERS):
                    for k in range(KERNEL):
                        grad_conv_w[f, :, k] = emb_pad[:, k:k+d, :].transpose(0,2,1) @ g_conv[:, :, f]
                grad_conv_w += L2 * conv_w
                # emb_seq grad
                g_emb_seq = np.zeros_like(emb_seq)
                for f in range(FILTERS):
                    for k in range(KERNEL):
                        g_emb_seq += g_conv[:, :, f:f+1] @ conv_w[f:f+1, :, k:k+1].transpose(0,2,1)
                # embedding grad via scatter
                grad_emb = np.zeros_like(emb)
                np.add.at(grad_emb, Xb.ravel(), g_emb_seq.reshape(-1, EMBED_DIM))
                grad_emb += L2 * emb
                # Adam update
                grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # evaluate on val
        logits_val, _, _, _ = forward(X_val)
        preds = logits_val.argmax(1)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_lr = lr

    # retrain on all data with best_lr
    emb = (rng.uniform(-1, 1, (256, EMBED_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (FILTERS, EMBED_DIM, KERNEL)) * math.sqrt(6.0 / (EMBED_DIM * KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X):
        n_loc = X.shape[0]
        emb_seq = emb[X]
        pad = KERNEL // 2
        emb_pad = np.pad(emb_seq, ((0,0),(pad,pad),(0,0)), mode='constant')
        conv_out = np.zeros((n_loc, d, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += emb_pad[:, k:k+d, :] @ conv_w[f, :, k].T
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)
        pooled = conv_out.max(axis=1)
        logits = pooled @ lin_w.T + lin_b
        return logits, pooled, conv_out, emb_seq

    def loss_grad(logits, y):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        probs /= len(y)
        return probs.astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, pooled, conv_out, emb_seq = forward(Xb)
            g = loss_grad(logits, yb)
            grad_lin_w = g.T @ pooled + L2 * lin_w
            grad_lin_b = g.sum(0)
            g_pooled = g @ lin_w
            g_conv = np.zeros_like(conv_out)
            max_idx = conv_out.argmax(axis=1)
            for i in range(len(yb)):
                for f in range(FILTERS):
                    g_conv[i, max_idx[i, f], f] = g_pooled[i, f]
            g_conv[conv_out <= 0] = 0
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = g_conv.sum(axis=(0,1))
            emb_pad = np.pad(emb_seq, ((0,0),(pad,pad),(0,0)), mode='constant')
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, :, k] = emb_pad[:, k:k+d, :].transpose(0,2,1) @ g_conv[:, :, f]
            grad_conv_w += L2 * conv_w
            g_emb_seq = np.zeros_like(emb_seq)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    g_emb_seq += g_conv[:, :, f:f+1] @ conv_w[f:f+1, :, k:k+1].transpose(0,2,1)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, Xb.ravel(), g_emb_seq.reshape(-1, EMBED_DIM))
            grad_emb += L2 * emb
            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= best_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, F, C, KERNEL; then arrays in order
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<6i", magic, d, EMBED_DIM, FILTERS, C, KERNEL)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN with shared embedding, kernel=3, ReLU, global max pooling, linear head. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4], K = hd[5];
    if (C < 1 || C > 256 || K != 3 || E != 4 || F != 8) { fprintf(stderr, "unsupported config\n"); return 3; }
    long expected = 24L
        + 256L * E
        + (long)F * E * K
        + F
        + (long)C * F
        + C;
    expected *= 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float emb_seq[64][4];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int c = 0; c < E; c++) emb_seq[t][c] = e[c];
        }

        // conv1d with padding=1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - pad;
                    if (src >= 0 && src < d) {
                        for (int c = 0; c < E; c++) {
                            sum += emb_seq[src][c] * conv_w[((f * E + c) * K) + kk];
                        }
                    }
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[c * F + f];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```