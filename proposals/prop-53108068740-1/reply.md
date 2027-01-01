```hypothesis
The anomaly task consists of 64-sample quantized sinusoids where 10% of windows contain a localized spike, level shift, or frequency change. A linear model on per-position z-scored bytes (label-linear) reaches ~0.969 accuracy but cannot capture local temporal patterns. A tiny 1D convolution over learned per-position byte embeddings (8 filters, kernel 3) followed by global max-pooling and a linear head should detect these local anomalies with minimal extra cost. If dev accuracy does not exceed 0.970, the added complexity is not justified.
```

```python
"""label-conv1d: 1D convolution over learned per-position byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Architecture: embed[64,256,E] -> conv1d(F filters, kernel 3, pad 1) -> ReLU -> global max pool -> linear(C=2).
Exported weights: magic 0x434F4E31, d,E,F,K,C; float32 embed[d*256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

E, F, K = 8, 8, 3          # embedding dim, filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2
    rng = np.random.default_rng(SEED)

    # parameters
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # forward
            # embed lookup: (B, d, E)
            e = embed[xb]                       # (B, d, E)
            # pad time dim: (B, d+2, E)
            ep = np.pad(e, ((0,0),(1,1),(0,0)), mode='constant')
            # convolution: for each filter, slide kernel
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += ep[:, k:k+d, :] @ conv_w[f, :, k]
                conv_out[:, :, f] += conv_b[f]
            h = np.maximum(conv_out, 0)         # ReLU
            pool = h.max(axis=1)                # (B, F)
            logits = pool @ lin_w + lin_b       # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B             # (B, C)

            # backward
            grad_lin_w = pool.T @ grad_logits
            grad_lin_b = grad_logits.sum(0)
            grad_pool = grad_logits @ lin_w.T   # (B, F)

            grad_h = np.zeros_like(h)
            # max pool gradient: route to argmax positions
            argmax = h.argmax(axis=1)           # (B, F)
            for b in range(B):
                for f in range(F):
                    grad_h[b, argmax[b, f], f] = grad_pool[b, f]

            grad_conv = grad_h * (conv_out > 0)  # ReLU mask
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_conv_w = np.zeros_like(conv_w)
            grad_embed = np.zeros_like(embed)

            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, :, k] = ep[:, k:k+d, :].transpose(0,2,1) @ grad_conv[:, :, f]  # (E, B) @ (B, d) -> (E, d)? Wait shapes.
                    # Actually ep[:, k:k+d, :] is (B, d, E), grad_conv[:,:,f] is (B, d)
                    # We want (E,) -> sum over B and d: ep[b, t, e] * grad_conv[b, t, f]
                    # So: (B, d, E) * (B, d, 1) -> sum over (B,d) -> (E,)
                    grad_conv_w[f, :, k] = (ep[:, k:k+d, :] * grad_conv[:, :, f, None]).sum(axis=(0,1))
                    # gradient wrt embed
                    grad_embed[xb[:, k:k+d], :, :] += (grad_conv[:, :, f, None] * conv_w[f, :, k]).reshape(B, d, E)

            grad_embed += L2 * embed
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t = 1  # we'll use a global step counter
            # For simplicity, use a single global step (not per-param)
            # But label-linear uses per-param Adam with global t. We'll do the same.
            # We'll keep a global step variable.
            pass  # placeholder, we'll restructure with a global step.

    # The above loop is incomplete; we need a proper training loop with global step.
    # Let's rewrite the training loop more carefully.

    # Re-init for clarity
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # forward
            e = embed[xb]                       # (B, d, E)
            ep = np.pad(e, ((0,0),(1,1),(0,0)), mode='constant')
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += ep[:, k:k+d, :] @ conv_w[f, :, k]
                conv_out[:, :, f] += conv_b[f]
            h = np.maximum(conv_out, 0)
            pool = h.max(axis=1)
            logits = pool @ lin_w + lin_b

            # loss grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            # backward
            grad_lin_w = pool.T @ grad_logits
            grad_lin_b = grad_logits.sum(0)
            grad_pool = grad_logits @ lin_w.T

            grad_h = np.zeros_like(h)
            argmax = h.argmax(axis=1)
            for b in range(B):
                for f in range(F):
                    grad_h[b, argmax[b, f], f] = grad_pool[b, f]

            grad_conv = grad_h * (conv_out > 0)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_conv_w = np.zeros_like(conv_w)
            grad_embed = np.zeros_like(embed)

            for f in range(F):
                for k in range(K):
                    # grad_conv_w[f, :, k] = (ep[:, k:k+d, :] * grad_conv[:, :, f, None]).sum(axis=(0,1))
                    # More efficient: tensordot
                    grad_conv_w[f, :, k] = np.tensordot(ep[:, k:k+d, :], grad_conv[:, :, f], axes=([0,1],[0,1]))
                    # grad_embed: for each position t in 0..d-1, the contribution comes from k where t = k:k+d -> k = t - k_offset? Actually ep[:, k:k+d, :] corresponds to original positions t=0..d-1.
                    # So grad_embed for position t gets contribution from filter f, kernel k: grad_conv[:, t, f] * conv_w[f, :, k]
                    # We can accumulate by iterating t? But we can use the fact that xb gives the byte indices.
                    # For each example b, position t, byte value v = xb[b, t], the gradient is sum over f,k where k such that t in [k, k+d-1]? Actually for a given t, it appears in ep at index k+t for each k? No.
                    # ep[:, k:k+d, :] has time indices 0..d-1 corresponding to original t=0..d-1.
                    # So for each t, the gradient from filter f, kernel k is grad_conv[:, t, f] * conv_w[f, :, k].
                    # We can do:
                    # grad_embed[xb[:, t], :, :] += grad_conv[:, t, f, None] * conv_w[f, :, k] for each t, but that's a loop.
                    # Instead, we can do a vectorized scatter-add using the fact that xb is (B, d).
                    # We'll loop over t (64 is small).
                    for t in range(d):
                        v = xb[:, t]
                        grad_embed[v, :, :] += (grad_conv[:, t, f, None] * conv_w[f, :, k]).reshape(B, E)

            grad_embed += L2 * embed
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** step)
                v_hat = v / (1 - beta2 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # export weights
    magic = 0x434F4E31
    out = struct.pack("<5i", magic, d, E, F, K, C)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434F4E31, int32 d,E,F,K,C; float32 embed[d*256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *conv_w = embed + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = (float *)malloc((size_t)d * E * sizeof(float));
    float *conv_out = (float *)malloc((size_t)d * F * sizeof(float));
    float *pool = (float *)malloc((size_t)F * sizeof(float));
    float *logits = (float *)malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed lookup
        for (int t = 0; t < d; t++) {
            const float *src = embed + ((long)t * 256 + xi[t]) * E;
            float *dst = emb + (long)t * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // convolution with padding 1 (zero padding)
        for (int f = 0; f < F; f++) {
            const float *bias = conv_b + f;
            const float *w = conv_w + (long)f * E * K;
            for (int t = 0; t < d; t++) {
                float sum = *bias;
                for (int kk = 0; kk < K; kk++) {
                    int tp = t + kk - 1; // -1, 0, 1
                    if (tp >= 0 && tp < d) {
                        const float *e = emb + (long)tp * E;
                        const float *kw = w + (long)kk * E;
                        for (int e_idx = 0; e_idx < E; e_idx++) {
                            sum += e[e_idx] * kw[e_idx];
                        }
                    }
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool over time
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * lin_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pool); free(logits);
    return 0;
}
```