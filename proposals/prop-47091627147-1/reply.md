```hypothesis
Family: label-cnn (1D CNN with byte embeddings, global max pooling, and a dense layer).
Why: The task is next-character prediction from 16 bytes of context. Kneser-Ney excels at n-gram statistics but cannot learn position-invariant features or distributed representations. A small CNN shares filters across positions, capturing local character patterns (like n-grams) with far fewer parameters than position-specific tables, and the embedding layer allows generalization across similar bytes. With ~18k parameters it should fit the 24k training examples without severe overfitting, especially with early stopping on the tuning split.
Failure signal: If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline) or inference cost per item is significantly higher than label-linear (~7k Ir/item), the hypothesis is wrong.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture
EMBED_DIM = 32
CONV_OUT = 64
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(rng):
    emb = rng.normal(0, 0.02, (256, EMBED_DIM)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMBED_DIM * KERNEL_SIZE)), (CONV_OUT, EMBED_DIM, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(CONV_OUT, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / CONV_OUT), (65, CONV_OUT)).astype(np.float32)
    dense_b = np.zeros(65, np.float32)
    return [emb, conv_w, conv_b, dense_w, dense_b]

def forward(params, X, training=True):
    emb, conv_w, conv_b, dense_w, dense_b = params
    N = X.shape[0]
    X_emb = emb[X]  # (N, 16, EMBED_DIM)
    conv_out = np.zeros((N, 16, CONV_OUT), np.float32)
    for c in range(CONV_OUT):
        for k in range(KERNEL_SIZE):
            for i in range(16):
                idx = i + k - 1
                if 0 <= idx < 16:
                    conv_out[:, i, c] += np.dot(X_emb[:, idx, :], conv_w[c, :, k])
        conv_out[:, :, c] += conv_b[c]
    conv_out = np.maximum(conv_out, 0)
    pooled = np.max(conv_out, axis=1)
    logits = pooled @ dense_w.T + dense_b
    return logits, pooled, conv_out, X_emb

def loss_grad(logits, y):
    N = logits.shape[0]
    logits_max = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - logits_max)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N
    return probs

def backward(params, X, y, logits, pooled, conv_out, X_emb, dlogits):
    emb, conv_w, conv_b, dense_w, dense_b = params
    N = X.shape[0]
    d_dense_w = dlogits.T @ pooled
    d_dense_b = dlogits.sum(axis=0)
    d_pooled = dlogits @ dense_w
    argmax = np.argmax(conv_out, axis=1)
    d_conv_out = np.zeros_like(conv_out)
    for c in range(CONV_OUT):
        d_conv_out[np.arange(N), argmax[:, c], c] = d_pooled[:, c]
    d_conv_out[conv_out <= 0] = 0
    d_conv_w = np.zeros_like(conv_w)
    d_conv_b = np.zeros_like(conv_b)
    d_emb = np.zeros_like(emb)
    for c in range(CONV_OUT):
        for k in range(KERNEL_SIZE):
            for i in range(16):
                idx = i + k - 1
                if 0 <= idx < 16:
                    d_conv_w[c, :, k] += X_emb[:, idx, :].T @ d_conv_out[:, i, c]
                    np.add.at(d_emb, X[:, idx], d_conv_out[:, i, c][:, None] * conv_w[c, :, k][None, :])
        d_conv_b[c] = d_conv_out[:, :, c].sum()
    d_emb += L2 * emb
    d_conv_w += L2 * conv_w
    d_dense_w += L2 * dense_w
    return [d_emb, d_conv_w, d_conv_b, d_dense_w, d_dense_b]

def adam_step(params, grads, state, t, lr):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65
    d = card["input"]["bytes"]
    assert d == 16
    N = X_all.shape[0]
    val_size = N // 5
    train_size = N - val_size
    X_train, y_train = X_all[:train_size], y_all[:train_size]
    X_val, y_val = X_all[train_size:], y_all[train_size:]
    rng = np.random.default_rng(SEED)
    params = init_params(rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    best_val_acc = -1
    best_epoch = 0
    best_params = None
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_train[idx], y_train[idx]
            logits, pooled, conv_out, X_emb = forward(params, X_batch)
            dlogits = loss_grad(logits, y_batch)
            grads = backward(params, X_batch, y_batch, logits, pooled, conv_out, X_emb, dlogits)
            t += 1
            params, state = adam_step(params, grads, state, t, LR)
        val_logits, _, _, _ = forward(params, X_val, training=False)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= PATIENCE:
            break
    print(f"Best epoch {best_epoch}, val_acc {best_val_acc:.4f}, retraining on full data")
    params = init_params(rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_all[idx], y_all[idx]
            logits, pooled, conv_out, X_emb = forward(params, X_batch)
            dlogits = loss_grad(logits, y_batch)
            grads = backward(params, X_batch, y_batch, logits, pooled, conv_out, X_emb, dlogits)
            t += 1
            params, state = adam_step(params, grads, state, t, LR)
    emb, conv_w, conv_b, dense_w, dense_b = params
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, EMBED_DIM, CONV_OUT, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    long nw, nx = 0, N = atol(argv[3]);
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], embed_dim = hd[2], conv_out = hd[3], C = hd[4];
    if (d != 16 || embed_dim != 32 || conv_out != 64 || C != 65) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    long expected = 20
        + 4L * 256 * embed_dim
        + 4L * conv_out * embed_dim * 3
        + 4L * conv_out
        + 4L * C * conv_out
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256 * embed_dim;
    const float *conv_b = conv_w + conv_out * embed_dim * 3;
    const float *dense_w = conv_b + conv_out;
    const float *dense_b = dense_w + C * conv_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;

    float emb_buf[16 * 32];
    float conv_buf[16 * 64];
    float pooled[64];
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < 16; p++) {
            const float *e = emb + xi[p] * embed_dim;
            memcpy(emb_buf + p * embed_dim, e, embed_dim * sizeof(float));
        }

        for (int c = 0; c < conv_out; c++) {
            const float *bias = conv_b + c;
            const float *kw = conv_w + c * embed_dim * 3;
            for (int p = 0; p < 16; p++) {
                float sum = *bias;
                for (int k_off = 0; k_off < 3; k_off++) {
                    int idx = p + k_off - 1;
                    if (idx >= 0 && idx < 16) {
                        const float *in_vec = emb_buf + idx * embed_dim;
                        for (int e = 0; e < embed_dim; e++) {
                            sum += in_vec[e] * kw[e * 3 + k_off];
                        }
                    }
                }
                conv_buf[p * conv_out + c] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int c = 0; c < conv_out; c++) {
            float m = conv_buf[c];
            for (int p = 1; p < 16; p++) {
                float v = conv_buf[p * conv_out + c];
                if (v > m) m = v;
            }
            pooled[c] = m;
        }

        for (int cls = 0; cls < C; cls++) {
            float sum = dense_b[cls];
            const float *dw = dense_w + cls * conv_out;
            for (int c = 0; c < conv_out; c++) {
                sum += pooled[c] * dw[c];
            }
            logits[cls] = sum;
        }

        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) {
            if (logits[cls] > logits[best]) best = (unsigned char)cls;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```