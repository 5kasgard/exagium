```hypothesis
Family: label-charconv. Uses shared byte embeddings (256→32) and multi-kernel 1D convolutions (k=2,3,4,5, 32 filters each) with ReLU and max-over-time pooling, followed by a linear layer to 65 classes. Captures local character n-gram patterns of varying lengths with position invariance, while shared embeddings generalize across positions. Expect to beat Kneser-Ney (0.5157) by learning distributed representations and non-linear feature combinations. If dev accuracy stays below 0.51, local convolutions alone are insufficient for 16-byte context.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
D = 32            # embedding dimension
F = 32            # filters per kernel size
KERNEL_SIZES = [2, 3, 4, 5]
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 40
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    probs[np.arange(len(y)), y] -= 1.0
    probs /= len(y)
    return loss, probs.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split (last 20%) - not used for final training, but we could early stop.
    # We train on all data for fixed epochs.

    rng = np.random.default_rng(SEED)
    # Parameters
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W_kernels = []
    b_kernels = []
    for k in KERNEL_SIZES:
        W = (rng.normal(0, math.sqrt(2.0 / (k * D)), (F, k, D))).astype(np.float32)
        b = np.zeros(F, np.float32)
        W_kernels.append(W)
        b_kernels.append(b)
    num_features = len(KERNEL_SIZES) * F
    W_out = (rng.normal(0, math.sqrt(2.0 / num_features), (C, num_features))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [E] + [p for pair in zip(W_kernels, b_kernels) for p in pair] + [W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            emb = E[xb]  # (bs, d, D)
            pool_all = []
            pool_pos_all = []
            relu_all = []  # list per kernel: (bs, num_pos, F)
            conv_all = []  # list per kernel: (bs, num_pos, F)

            for ki, k in enumerate(KERNEL_SIZES):
                W = W_kernels[ki].reshape(F, k * D)
                b = b_kernels[ki]
                num_pos = d - k + 1
                conv_k = np.zeros((bs, num_pos, F), np.float32)
                for i in range(num_pos):
                    window = emb[:, i:i+k, :].reshape(bs, k * D)
                    conv_k[:, i, :] = window @ W.T + b
                relu_k = np.maximum(conv_k, 0)
                pool_k = relu_k.max(axis=1)
                pos_k = relu_k.argmax(axis=1)
                pool_all.append(pool_k)
                pool_pos_all.append(pos_k)
                relu_all.append(relu_k)
                conv_all.append(conv_k)

            pool_cat = np.concatenate(pool_all, axis=1)  # (bs, num_features)
            logits = pool_cat @ W_out.T + b_out
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backward
            dpool_cat = dlogits @ W_out  # (bs, num_features)
            dW_out = (dlogits.T @ pool_cat) / bs + L2 * W_out
            db_out = dlogits.sum(axis=0) / bs

            dpool_idx = 0
            dE = np.zeros_like(E)
            grads = [None] * len(params)
            grads[-2] = dW_out
            grads[-1] = db_out

            for ki, k in enumerate(KERNEL_SIZES):
                dpool = dpool_cat[:, dpool_idx:dpool_idx + F]
                dpool_idx += F
                pos = pool_pos_all[ki]
                relu = relu_all[ki]
                conv = conv_all[ki]
                num_pos = d - k + 1

                # Max pooling backward
                drelu = np.zeros_like(relu)
                for i in range(bs):
                    for f in range(F):
                        drelu[i, pos[i, f], f] = dpool[i, f]
                # ReLU backward
                drelu *= (conv > 0).astype(np.float32)

                W = W_kernels[ki]
                W_flat = W.reshape(F, k * D)
                dW_flat = np.zeros_like(W_flat)
                db = np.zeros(F, np.float32)
                demb = np.zeros_like(emb)

                for p in range(num_pos):
                    window = emb[:, p:p+k, :].reshape(bs, k * D)
                    dW_flat += (drelu[:, p, :].T @ window) / bs
                    db += drelu[:, p, :].sum(axis=0) / bs
                    # gradient wrt embedding window
                    dwin = drelu[:, p, :] @ W_flat  # (bs, k*D)
                    demb[:, p:p+k, :] += dwin.reshape(bs, k, D)

                grads[1 + 2*ki] = dW_flat.reshape(F, k, D) + L2 * W
                grads[2 + 2*ki] = db
                # Embedding gradient: scatter add
                np.add.at(dE, xb, demb)

            grads[0] = dE + L2 * E

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    out = bytearray()
    out += struct.pack("<i", MAGIC)
    out += struct.pack("<i", d)
    out += struct.pack("<i", D)
    out += struct.pack("<i", F)
    out += struct.pack("<i", len(KERNEL_SIZES))
    out += struct.pack("<" + "i" * len(KERNEL_SIZES), *KERNEL_SIZES)
    out += struct.pack("<i", C)
    out += E.astype("<f4").tobytes()
    for ki, k in enumerate(KERNEL_SIZES):
        out += W_kernels[ki].astype("<f4").tobytes()
        out += b_kernels[ki].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], F = hd[3], nk = hd[4];
    if (nk != 4) { fprintf(stderr, "unexpected kernel count\n"); return 3; }
    int kernel_sizes[4];
    memcpy(kernel_sizes, hd + 5, 4 * sizeof(int));
    int C = hd[9];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }

    const float *ptr = (const float *)(hd + 5 + 4);
    const float *E = ptr; ptr += 256 * D;
    const float *W_kernels[4];
    const float *b_kernels[4];
    for (int ki = 0; ki < 4; ki++) {
        int k = kernel_sizes[ki];
        W_kernels[ki] = ptr; ptr += F * k * D;
        b_kernels[ki] = ptr; ptr += F;
    }
    int num_features = 4 * F;
    const float *W_out = ptr; ptr += C * num_features;
    const float *b_out = ptr; ptr += C;
    if ((const unsigned char *)ptr - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(d * D * sizeof(float));
    float *pool_cat = malloc(num_features * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *conv_buf = malloc((d * F) * sizeof(float)); // max num_pos * F for k=2
    float *relu_buf = malloc((d * F) * sizeof(float));
    int *pool_pos = malloc(d * F * sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = E + xi[j] * D;
            memcpy(emb + j * D, e, D * sizeof(float));
        }

        int feat_idx = 0;
        for (int ki = 0; ki < 4; ki++) {
            int k = kernel_sizes[ki];
            const float *W = W_kernels[ki];
            const float *b = b_kernels[ki];
            int num_pos = d - k + 1;
            // Initialize max pool
            for (int f = 0; f < F; f++) {
                pool_cat[feat_idx + f] = -1e30f;
                pool_pos[feat_idx + f] = -1;
            }
            for (int p = 0; p < num_pos; p++) {
                // Convolution for this position
                for (int f = 0; f < F; f++) {
                    float sum = b[f];
                    const float *wf = W + f * k * D;
                    for (int kk = 0; kk < k; kk++) {
                        const float *emb_win = emb + (p + kk) * D;
                        for (int dd = 0; dd < D; dd++) {
                            sum += emb_win[dd] * wf[kk * D + dd];
                        }
                    }
                    conv_buf[p * F + f] = sum;
                    float relu = sum > 0 ? sum : 0;
                    relu_buf[p * F + f] = relu;
                    if (relu > pool_cat[feat_idx + f]) {
                        pool_cat[feat_idx + f] = relu;
                        pool_pos[feat_idx + f] = p;
                    }
                }
            }
            feat_idx += F;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            const float *w = W_out + c * num_features;
            for (int f = 0; f < num_features; f++) {
                sum += pool_cat[f] * w[f];
            }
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