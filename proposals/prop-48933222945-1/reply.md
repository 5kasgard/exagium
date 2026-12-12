```hypothesis
A small character-level CNN with kernel sizes 1–4 and global max pooling learns distributed n‑gram representations and non‑linear combinations, potentially surpassing Kneser‑Ney’s explicit counting by sharing statistical strength across similar patterns. The fixed 16‑byte context keeps compute low (≈10k params). If it fails, local n‑grams alone are insufficient without explicit backoff smoothing.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture
D = 16            # embedding dimension
F = 32            # filters per kernel size
KERNEL_SIZES = (1, 2, 3, 4)
K = len(KERNEL_SIZES)
TOTAL_FILTERS = F * K
C = 65            # classes (fixed by card)

# Training hyperparams
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier_fan_in(fan_in):
    return np.sqrt(6.0 / fan_in)

def init_params(rng):
    # embedding: 256 x D
    emb = (rng.uniform(-1, 1, (256, D)) * xavier_fan_in(256)).astype(np.float32)
    conv_w = []
    conv_b = []
    for k in KERNEL_SIZES:
        # weight: F x D x k
        w = (rng.uniform(-1, 1, (F, D, k)) * xavier_fan_in(D * k)).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_w.append(w)
        conv_b.append(b)
    # linear: C x TOTAL_FILTERS
    lin_w = (rng.uniform(-1, 1, (C, TOTAL_FILTERS)) * xavier_fan_in(TOTAL_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return [emb] + conv_w + conv_b + [lin_w, lin_b]

def pack_params(params):
    """Flatten parameter list for Adam state."""
    flat = []
    shapes = []
    for p in params:
        flat.append(p.ravel())
        shapes.append(p.shape)
    return np.concatenate(flat), shapes

def unpack_params(flat, shapes):
    out = []
    idx = 0
    for shp in shapes:
        sz = int(np.prod(shp))
        out.append(flat[idx:idx+sz].reshape(shp))
        idx += sz
    return out

def forward_batch(X_batch, params, train=True):
    """X_batch: (B, 16) uint8. Returns logits (B, C) and cache for backward."""
    emb, *rest = params
    conv_w = rest[:K]
    conv_b = rest[K:2*K]
    lin_w, lin_b = rest[2*K], rest[2*K+1]

    B = X_batch.shape[0]
    # Embedding lookup
    emb_seq = emb[X_batch]                     # (B, 16, D)
    pool_outs = []
    cache = {'emb_seq': emb_seq, 'conv_out': [], 'relu_mask': [], 'pool_idx': []}

    for ki, k in enumerate(KERNEL_SIZES):
        W = conv_w[ki]        # (F, D, k)
        b = conv_b[ki]        # (F,)
        L = 16 - k + 1
        conv_out = np.zeros((B, L, F), np.float32)
        # Convolution: vectorized over batch and filters, loop over kernel positions
        for t in range(L):
            # emb_seq[:, t:t+k, :] -> (B, k, D)
            # W -> (F, D, k) -> transpose to (k, D, F) for matmul
            # We do: (B, k, D) @ (D, k, F) -> (B, k, F) then sum over k? Better: reshape.
            # Simpler: loop over filter and position? Since F=32, k<=4, B<=64, loops are fine.
            # We'll use einsum for clarity and speed.
            # conv_out[b, t, f] = sum_{d,i} emb_seq[b, t+i, d] * W[f, d, i]
            conv_out[:, t, :] = np.einsum('bdi,fdi->bf', emb_seq[:, t:t+k, :], W)
        conv_out += b
        cache['conv_out'].append(conv_out)
        relu_mask = (conv_out > 0).astype(np.float32)
        cache['relu_mask'].append(relu_mask)
        relu_out = conv_out * relu_mask
        # Global max pooling over time
        pool_idx = np.argmax(relu_out, axis=1)           # (B, F)
        pool_val = np.max(relu_out, axis=1)              # (B, F)
        cache['pool_idx'].append(pool_idx)
        pool_outs.append(pool_val)

    concat = np.concatenate(pool_outs, axis=1)           # (B, TOTAL_FILTERS)
    logits = concat @ lin_w.T + lin_b                    # (B, C)
    cache['concat'] = concat
    return logits, cache

def backward_batch(X_batch, y_batch, logits, cache, params):
    """Compute gradients for all params. Returns list of grad arrays same shape as params."""
    emb, *rest = params
    conv_w = rest[:K]
    conv_b = rest[K:2*K]
    lin_w, lin_b = rest[2*K], rest[2*K+1]

    B = X_batch.shape[0]
    # Softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(B), y_batch] -= 1.0
    probs /= B                                        # (B, C)

    # Linear layer gradients
    concat = cache['concat']                          # (B, TOTAL_FILTERS)
    grad_lin_w = probs.T @ concat                     # (C, TOTAL_FILTERS)
    grad_lin_b = probs.sum(axis=0)                    # (C,)
    grad_concat = probs @ lin_w                       # (B, TOTAL_FILTERS)

    # Backprop through pooling and conv for each kernel
    grad_emb_seq = np.zeros_like(cache['emb_seq'])    # (B, 16, D)
    grad_conv_w = []
    grad_conv_b = []
    offset = 0
    for ki, k in enumerate(KERNEL_SIZES):
        Fk = F
        pool_idx = cache['pool_idx'][ki]              # (B, F)
        relu_mask = cache['relu_mask'][ki]            # (B, L, F)
        conv_out = cache['conv_out'][ki]              # (B, L, F)
        L = 16 - k + 1

        # Gradient wrt relu_out (after pooling)
        grad_relu = np.zeros((B, L, Fk), np.float32)
        # Scatter grad_concat[:, offset:offset+Fk] to max positions
        for b in range(B):
            for f in range(Fk):
                t = pool_idx[b, f]
                grad_relu[b, t, f] = grad_concat[b, offset + f]
        offset += Fk

        # ReLU gradient
        grad_conv = grad_relu * relu_mask             # (B, L, F)

        # Convolution weight and bias gradients
        # grad_conv_w[f, d, i] = sum_{b,t} grad_conv[b, t, f] * emb_seq[b, t+i, d]
        gw = np.zeros((Fk, D, k), np.float32)
        for t in range(L):
            # grad_conv[:, t, :] -> (B, Fk)
            # emb_seq[:, t:t+k, :] -> (B, k, D)
            # We want to accumulate over b: (B, Fk) and (B, k, D) -> (Fk, D, k)
            # Use einsum: btf, bkd -> fdk
            gw += np.einsum('bf,bkd->fdk', grad_conv[:, t, :], emb_seq[:, t:t+k, :])
        grad_conv_w.append(gw)
        grad_conv_b.append(grad_conv.sum(axis=(0,1)))   # (Fk,)

        # Gradient wrt emb_seq
        # For each t in 0..L-1, each i in 0..k-1:
        # grad_emb_seq[b, t+i, d] += sum_f grad_conv[b, t, f] * W[f, d, i]
        # We can loop over t and i, or use einsum.
        # grad_conv: (B, L, Fk), W: (Fk, D, k) -> want (B, 16, D)
        # For each i, we add grad_conv[:, :, :] @ W[:, :, i].T to grad_emb_seq[:, i:i+L, :]
        for i in range(k):
            # grad_conv @ W[:, :, i].T  -> (B, L, D)
            grad_emb_seq[:, i:i+L, :] += grad_conv @ conv_w[ki][:, :, i].T

    # Embedding gradient: accumulate over positions
    grad_emb = np.zeros_like(emb)
    np.add.at(grad_emb, X_batch.ravel(), grad_emb_seq.reshape(-1, D))

    # L2 regularization gradients
    grad_emb += L2 * emb
    for ki in range(K):
        grad_conv_w[ki] += L2 * conv_w[ki]
    grad_lin_w += L2 * lin_w

    return [grad_emb] + grad_conv_w + grad_conv_b + [grad_lin_w, grad_lin_b]

def adam_step(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    """params and grads are lists of arrays; state is list of (m, v)."""
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    params = init_params(rng)
    flat, shapes = pack_params(params)
    state = [(np.zeros_like(flat), np.zeros_like(flat))]  # single flat state for simplicity
    # Actually Adam per parameter tensor is better; we'll keep per-tensor state.
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward_batch(Xb, params)
            grads = backward_batch(Xb, yb, logits, cache, params)
            t += 1
            params, state = adam_step(params, grads, state, t)

    # Export weights
    emb, *rest = params
    conv_w = rest[:K]
    conv_b = rest[K:2*K]
    lin_w, lin_b = rest[2*K], rest[2*K+1]

    # Binary format: magic, d, D, F, K, kernel_sizes..., C
    # Then emb (256*D), then for each kernel: conv_w (F*D*k), conv_b (F)
    # Then lin_w (C*TOTAL_FILTERS), lin_b (C)
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<iiiii", magic, 16, D, F, K)
    header += struct.pack("<" + "i"*K, *KERNEL_SIZES)
    header += struct.pack("<i", C)

    body = emb.astype("<f4").tobytes()
    for ki in range(K):
        body += conv_w[ki].astype("<f4").tobytes()
        body += conv_b[ki].astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wbuf[0] | wbuf[1]<<8 | wbuf[2]<<16 | (uint32_t)wbuf[3]<<24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    int d = hd[1], D = hd[2], F = hd[3], K = hd[4];
    if (d != 16 || D != 16 || F != 32 || K != 4) { fprintf(stderr, "unexpected arch\n"); return 3; }
    int kernel_sizes[4];
    memcpy(kernel_sizes, &hd[5], 4*sizeof(int32_t));
    int C = hd[5+K];
    if (C != 65) { fprintf(stderr, "bad classes\n"); return 3; }

    const float *ptr = (const float *)(hd + 5 + K + 1); // after header
    const float *emb = ptr; ptr += 256 * D;
    const float *conv_w[4], *conv_b[4];
    for (int ki = 0; ki < K; ki++) {
        int k = kernel_sizes[ki];
        conv_w[ki] = ptr; ptr += F * D * k;
        conv_b[ki] = ptr; ptr += F;
    }
    const float *lin_w = ptr; ptr += C * (F * K);
    const float *lin_b = ptr; ptr += C;

    // Validate total size
    long expected = (5 + K + 1) * 4 + (256*D + F*K*(D*4+1) + C*(F*K+1)) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(16 * D * sizeof(float));
    float *conv_out = malloc(16 * F * sizeof(float)); // max L=16
    float *relu_out = malloc(16 * F * sizeof(float));
    float *pool_val = malloc(F * K * sizeof(float));
    int *pool_idx = malloc(F * K * sizeof(int));
    float *concat = malloc(F * K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embedding lookup
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * D;
            memcpy(emb_seq + t * D, e, D * sizeof(float));
        }

        // Convolution + ReLU + max pooling for each kernel
        int offset = 0;
        for (int ki = 0; ki < K; ki++) {
            int ks = kernel_sizes[ki];
            int L = 16 - ks + 1;
            const float *W = conv_w[ki];
            const float *b = conv_b[ki];
            // Initialize conv_out with bias
            for (int t = 0; t < L; t++)
                for (int f = 0; f < F; f++)
                    conv_out[t*F + f] = b[f];
            // Convolution
            for (int t = 0; t < L; t++) {
                for (int ii = 0; ii < ks; ii++) {
                    const float *e = emb_seq + (t + ii) * D;
                    for (int f = 0; f < F; f++) {
                        const float *w = W + (f * D + 0) * ks + ii; // W[f, d, ii] stride?
                        // W layout: [F][D][ks] -> index f*D*ks + d*ks + ii
                        float sum = 0.0f;
                        for (int d = 0; d < D; d++) {
                            sum += e[d] * W[f * D * ks + d * ks + ii];
                        }
                        conv_out[t*F + f] += sum;
                    }
                }
            }
            // ReLU and max pooling
            for (int f = 0; f < F; f++) {
                float maxv = -1e30f;
                int maxi = 0;
                for (int t = 0; t < L; t++) {
                    float v = conv_out[t*F + f];
                    if (v > 0) v = v; else v = 0;
                    relu_out[t*F + f] = v;
                    if (v > maxv) { maxv = v; maxi = t; }
                }
                pool_val[offset + f] = maxv;
                pool_idx[offset + f] = maxi;
            }
            offset += F;
        }

        // Concatenate pool_val -> concat (already in pool_val)
        memcpy(concat, pool_val, F*K*sizeof(float));

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int j = 0; j < F*K; j++) {
                sum += concat[j] * lin_w[c * (F*K) + j];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```