```hypothesis
Family: label-cnn (character-level CNN with embeddings and multi-width 1D convolutions).
Why: The task is next-character prediction from 16 bytes of context. A small CNN can learn n-gram features of varying lengths (like Kneser-Ney) but with neural generalization and parameter sharing across positions. Embeddings reduce dimensionality vs one-hot; multiple filter widths (2,3,4,5) capture different n-gram orders; global max-pooling gives position invariance. This should exceed label-kn's 0.5157 dev accuracy while remaining fast (few thousand instructions/item). Failure sign: dev accuracy ≤ 0.51.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embedding (256xE) -> 1D convs (widths 2,3,4,5, F filters each, ReLU) -> global max-pool -> dense -> 65 classes.
Exported weights: magic 0x434E4E31, d, E, F, n_k, kernel_sizes[4], C; then float32 arrays in order."""
import json, math, struct, sys

import numpy as np

E = 16          # embedding dim
F = 32          # filters per kernel size
KERNEL_SIZES = [2, 3, 4, 5]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng, d, C):
    # embed: (256, E)
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv weights: list of (k, E, F), biases: list of (F,)
    conv_w, conv_b = [], []
    for k in KERNEL_SIZES:
        fan_in = k * E
        w = (rng.uniform(-1, 1, (k, E, F)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_w.append(w)
        conv_b.append(b)
    # dense: (n_k * F, C)
    n_k = len(KERNEL_SIZES)
    dense_in = n_k * F
    dense_w = (rng.uniform(-1, 1, (dense_in, C)) * math.sqrt(6.0 / dense_in)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    return [embed] + conv_w + conv_b + [dense_w, dense_b]


def forward(params, X, d, C):
    """X: (n, d) uint8 -> logits (n, C) float32"""
    embed = params[0]
    n = X.shape[0]
    n_k = len(KERNEL_SIZES)
    # embedding lookup
    emb = embed[X]  # (n, d, E)
    # conv + max-pool for each kernel size
    pooled = []
    idx = 1
    for ki, k in enumerate(KERNEL_SIZES):
        w = params[idx]; b = params[idx + 1]; idx += 2
        # valid convolution: output length d - k + 1
        out_len = d - k + 1
        conv_out = np.zeros((n, out_len, F), np.float32)
        for pos in range(out_len):
            window = emb[:, pos:pos + k, :]  # (n, k, E)
            # (n, k, E) @ (k, E, F) -> (n, F)
            conv_out[:, pos, :] = np.einsum('nke,kef->nf', window, w) + b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max over positions
        pooled.append(conv_out.max(axis=1))  # (n, F)
    # concatenate pooled features
    feat = np.concatenate(pooled, axis=1)  # (n, n_k*F)
    # dense
    dense_w, dense_b = params[-2], params[-1]
    logits = feat @ dense_w + dense_b
    return logits


def loss_grad(params, X, y, d, C):
    n = X.shape[0]
    embed = params[0]
    n_k = len(KERNEL_SIZES)
    # forward with intermediate storage for backward
    emb = embed[X]  # (n, d, E)
    conv_outs = []
    pooled = []
    pool_idx = []  # (n, F) argmax positions for each kernel
    idx = 1
    for ki, k in enumerate(KERNEL_SIZES):
        w = params[idx]; b = params[idx + 1]; idx += 2
        out_len = d - k + 1
        conv_out = np.zeros((n, out_len, F), np.float32)
        for pos in range(out_len):
            window = emb[:, pos:pos + k, :]
            conv_out[:, pos, :] = np.einsum('nke,kef->nf', window, w) + b
        # ReLU
        relu_mask = conv_out > 0
        np.maximum(conv_out, 0, out=conv_out)
        # max-pool
        max_pos = conv_out.argmax(axis=1)  # (n, F)
        pooled.append(conv_out[np.arange(n)[:, None], max_pos, np.arange(F)])
        pool_idx.append(max_pos)
        conv_outs.append((conv_out, relu_mask, w))
    feat = np.concatenate(pooled, axis=1)  # (n, n_k*F)
    dense_w, dense_b = params[-2], params[-1]
    logits = feat @ dense_w + dense_b
    # softmax + cross-entropy gradient
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    loss = -np.log(np.maximum(probs[np.arange(n), y] + 1e-12, 1e-12)).mean()
    # backward
    grads = [np.zeros_like(p) for p in params]
    # dense
    grads[-2] = feat.T @ probs + L2 * dense_w
    grads[-1] = probs.sum(axis=0)
    # backprop to feat
    grad_feat = probs @ dense_w.T  # (n, n_k*F)
    # split grad_feat per kernel
    offset = 0
    for ki, k in enumerate(KERNEL_SIZES):
        Fk = F
        grad_pool = grad_feat[:, offset:offset + Fk]  # (n, F)
        offset += Fk
        conv_out, relu_mask, w = conv_outs[ki]
        max_pos = pool_idx[ki]
        # gradient through max-pool: only max positions get gradient
        grad_conv = np.zeros_like(conv_out)
        grad_conv[np.arange(n)[:, None], max_pos, np.arange(F)] = grad_pool
        # through ReLU
        grad_conv *= relu_mask
        # gradient for conv weights and biases
        # grad_conv: (n, out_len, F)
        # emb windows: (n, out_len, k, E)
        out_len = d - k + 1
        # bias gradient
        grads[idx + 1] = grad_conv.sum(axis=(0, 1))  # (F,)
        # weight gradient: sum over n and positions of emb_window * grad_conv
        # emb: (n, d, E) -> windows (n, out_len, k, E)
        # we can compute by looping positions (small)
        w_grad = np.zeros_like(w)
        for pos in range(out_len):
            window = emb[:, pos:pos + k, :]  # (n, k, E)
            # (n, k, E) * (n, F)[:, None, :] -> sum over n -> (k, E, F)
            w_grad += np.einsum('nke,nf->kef', window, grad_conv[:, pos, :])
        grads[idx] = w_grad + L2 * w
        # gradient wrt emb: sum over kernels
        # grad_emb: (n, d, E)
        # For each position in conv_out, distribute gradient to emb window
        if ki == 0:
            grad_emb = np.zeros_like(emb)
        for pos in range(out_len):
            # grad_conv[:, pos, :] (n, F) @ w[:, :, :].transpose(1,2,0)? w is (k, E, F)
            # (n, F) @ (F, k, E) -> (n, k, E)
            grad_emb[:, pos:pos + k, :] += np.einsum('nf,fke->nke', grad_conv[:, pos, :], w)
        idx += 2
    # embedding gradient: scatter-add from grad_emb
    # grad_emb is (n, d, E), X is (n, d) indices
    np.add.at(grads[0], X, grad_emb)
    return loss, grads


def adam_update(params, grads, state, t, lr=LR):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    params = init_params(rng, d, C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = loss_grad(params, xb, yb, d, C)
            t += 1
            adam_update(params, grads, state, t)
    # pack weights
    # header: magic, d, E, F, n_k, kernel_sizes[4], C
    n_k = len(KERNEL_SIZES)
    header = struct.pack("<7i", 0x434E4E31, d, E, F, n_k, *KERNEL_SIZES, C)
    body = bytearray()
    for p in params:
        body.extend(p.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], n_k = hd[4];
    int kernel_sizes[4];
    for (int i = 0; i < n_k; i++) kernel_sizes[i] = hd[5 + i];
    int C = hd[5 + n_k];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    const float *p = (const float *)(hd + 5 + n_k + 1);
    const float *embed = p; p += 256 * E;
    const float *conv_w[4], *conv_b[4];
    for (int ki = 0; ki < n_k; ki++) {
        int k = kernel_sizes[ki];
        conv_w[ki] = p; p += k * E * F;
        conv_b[ki] = p; p += F;
    }
    const float *dense_w = p; p += n_k * F * C;
    const float *dense_b = p; p += C;
    long expected = 28 + 4L * (256 * E + n_k * F * (E + 1) + n_k * F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(16 * E * sizeof(float));
    float *conv_out = malloc(16 * F * sizeof(float));
    float *pooled = malloc(n_k * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            memcpy(emb_buf + j * E, e, E * sizeof(float));
        }
        // conv + max-pool per kernel
        int pool_idx = 0;
        for (int ki = 0; ki < n_k; ki++) {
            int ks = kernel_sizes[ki];
            int out_len = d - ks + 1;
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            for (int f = 0; f < F; f++) {
                float maxv = -1e30f;
                for (int pos = 0; pos < out_len; pos++) {
                    float sum = b[f];
                    for (int kk = 0; kk < ks; kk++) {
                        const float *emb = emb_buf + (pos + kk) * E;
                        const float *kw = w + (kk * E + 0) * F + f;
                        for (int e = 0; e < E; e++) sum += emb[e] * kw[e * F];
                    }
                    if (sum > 0 && sum > maxv) maxv = sum;
                }
                if (maxv == -1e30f) maxv = 0.0f;
                pooled[pool_idx++] = maxv;
            }
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < n_k * F; f++) sum += pooled[f] * dense_w[f * C + c];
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