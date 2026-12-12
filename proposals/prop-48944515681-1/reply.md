```hypothesis
A 1D CNN with shared embeddings and position-invariant filters captures local n-gram statistics
while generalizing across positions, beating Kneser-Ney's fixed-order counts on this 16-byte context task.
The model uses 8-dim embeddings, 16 filters of width 3, ReLU, global max-pool, and a linear head
(~2.5k parameters). Failure: dev accuracy ≤ 0.5157 (label-kn) or CPU cost > label-gbdt (131k Ir/item).
```

```python
import json, math, struct, sys

import numpy as np

# Fixed architecture (tuned on last 20% of train.in)
EMB_DIM = 8
NUM_FILTERS = 16
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 40
SAMPLES_PER_EPOCH = 600000  # virtual samples for epoch count


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split tuning (last 20%) for early stopping / hyperparams; here we just hardcode.
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.1, (C, EMB_DIM))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL_SIZE)), (NUM_FILTERS, EMB_DIM, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (C, NUM_FILTERS))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # Embedding lookup
        e = emb[xb]                     # (B, d, EMB_DIM)
        # Convolution
        conv_out = np.zeros((B, d - KERNEL_SIZE + 1, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            wf = conv_w[f]              # (EMB_DIM, KERNEL_SIZE)
            bf = conv_b[f]
            for p in range(d - KERNEL_SIZE + 1):
                window = e[:, p:p+KERNEL_SIZE, :]        # (B, KERNEL_SIZE, EMB_DIM)
                # dot over last two dims
                conv_out[:, p, f] = np.sum(window * wf.T[None, :, :], axis=(1,2)) + bf
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over positions
        pooled = np.max(conv_out, axis=1)                 # (B, NUM_FILTERS)
        # Linear
        logits = pooled @ lin_w.T + lin_b                 # (B, C)
        return logits, pooled, conv_out, e

    def loss_grad(logits, yb):
        # Softmax cross-entropy gradient w.r.t logits
        B = logits.shape[0]
        max_log = np.max(logits, axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / np.sum(exp_log, axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    def backward_batch(xb, yb, logits, pooled, conv_out, e, grad_logits):
        B = xb.shape[0]
        # grads for linear
        grad_lin_w = grad_logits.T @ pooled               # (C, NUM_FILTERS)
        grad_lin_b = grad_logits.sum(axis=0)              # (C,)
        # grad pooled
        grad_pooled = grad_logits @ lin_w                 # (B, NUM_FILTERS)
        # grad conv_out (max pool)
        grad_conv = np.zeros_like(conv_out)
        for f in range(NUM_FILTERS):
            for p in range(d - KERNEL_SIZE + 1):
                mask = (conv_out[:, p, f] == pooled[:, f])
                grad_conv[mask, p, f] = grad_pooled[mask, f]
        # grad ReLU
        grad_conv[conv_out <= 0] = 0.0
        # grad conv_w, conv_b
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(NUM_FILTERS):
            grad_conv_b[f] = grad_conv[:, :, f].sum()
            for p in range(d - KERNEL_SIZE + 1):
                window = e[:, p:p+KERNEL_SIZE, :]         # (B, KERNEL_SIZE, EMB_DIM)
                g = grad_conv[:, p, f][:, None, None]     # (B,1,1)
                grad_conv_w[f] += np.sum(g * window, axis=0).T   # (EMB_DIM, KERNEL_SIZE)
        # grad embeddings
        grad_emb = np.zeros_like(emb)
        for f in range(NUM_FILTERS):
            wf = conv_w[f]                                # (EMB_DIM, KERNEL_SIZE)
            for p in range(d - KERNEL_SIZE + 1):
                g = grad_conv[:, p, f]                    # (B,)
                # scatter into embedding positions
                for k in range(KERNEL_SIZE):
                    pos = p + k
                    idx = xb[:, pos]                      # (B,)
                    # vectorized scatter-add
                    np.add.at(grad_emb, idx, (g[:, None] * wf[:, k][None, :]))
        # L2 regularization gradients
        grad_emb += L2 * emb
        grad_conv_w += L2 * conv_w
        grad_lin_w += L2 * lin_w
        return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out, e = forward_batch(xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward_batch(xb, yb, logits, pooled, conv_out, e, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional validation (not used for early stop, but could be)
        # val_logits, _, _, _ = forward_batch(X_va)
        # val_acc = np.mean(np.argmax(val_logits, axis=1) == y_va)
        # print(f"epoch {ep+1}/{epochs} val_acc {val_acc:.4f}", file=sys.stderr)

    # Final training on all data (one more pass)
    for ep in range(1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, e = forward_batch(xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward_batch(xb, yb, logits, pooled, conv_out, e, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x434E4E31 ('CNN1')
    # int32: d, C, EMB_DIM, NUM_FILTERS, KERNEL_SIZE
    # float32 arrays in order: emb[C*EMB_DIM], conv_w[NUM_FILTERS*EMB_DIM*KERNEL_SIZE],
    # conv_b[NUM_FILTERS], lin_w[C*NUM_FILTERS], lin_b[C]
    header = struct.pack("<6i", 0x434E4E31, d, C, EMB_DIM, NUM_FILTERS, KERNEL_SIZE)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], EMB_DIM = hd[3], NUM_FILTERS = hd[4], KERNEL_SIZE = hd[5];
    long expected = 24L
        + 4L * ( (long)C * EMB_DIM
               + (long)NUM_FILTERS * EMB_DIM * KERNEL_SIZE
               + NUM_FILTERS
               + (long)C * NUM_FILTERS
               + C );
    if (nw != expected || C < 1 || C > 256 || d != 16 || KERNEL_SIZE != 3) {
        fprintf(stderr, "bad weights size or dims\n"); return 3;
    }
    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += C * EMB_DIM;
    const float *conv_w = p; p += NUM_FILTERS * EMB_DIM * KERNEL_SIZE;
    const float *conv_b = p; p += NUM_FILTERS;
    const float *lin_w = p; p += C * NUM_FILTERS;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * (d - KERNEL_SIZE + 1) * NUM_FILTERS);
    float *pooled = malloc(sizeof(float) * NUM_FILTERS);
    float *logits = malloc(sizeof(float) * C);
    float *emb_seq = malloc(sizeof(float) * d * EMB_DIM);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * EMB_DIM;
            memcpy(emb_seq + j * EMB_DIM, e, sizeof(float) * EMB_DIM);
        }

        // Convolution + ReLU
        int conv_len = d - KERNEL_SIZE + 1; // 14
        for (int f = 0; f < NUM_FILTERS; f++) {
            float bias = conv_b[f];
            const float *wf = conv_w + f * EMB_DIM * KERNEL_SIZE;
            for (int p = 0; p < conv_len; p++) {
                float sum = bias;
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    const float *win = emb_seq + (p + kk) * EMB_DIM;
                    const float *wk = wf + kk * EMB_DIM;
                    for (int c = 0; c < EMB_DIM; c++) sum += win[c] * wk[c];
                }
                conv_out[p * NUM_FILTERS + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < NUM_FILTERS; f++) {
            float mx = -1e30f;
            for (int p = 0; p < conv_len; p++) {
                float v = conv_out[p * NUM_FILTERS + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            const float *lw = lin_w + c * NUM_FILTERS;
            for (int f = 0; f < NUM_FILTERS; f++) sum += pooled[f] * lw[f];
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