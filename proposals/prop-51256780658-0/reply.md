```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that are local in time. A 1D convolutional network with a few filters can detect these patterns with shared weights across time, achieving higher accuracy than a linear model with fewer parameters and lower inference cost. If dev accuracy does not exceed label-linear by at least 1%, the family is not worthwhile.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
K = 16          # number of filters
L = 5           # filter length
H = 0           # no extra hidden layer
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
EMBED_DIM = 1   # each byte maps to a single float (learned embedding)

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
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters
    embed = (rng.normal(0, 0.01, (256, EMBED_DIM))).astype(np.float32)   # 256 x 1
    conv_w = (rng.normal(0, math.sqrt(2.0 / (L * EMBED_DIM)), (K, L, EMBED_DIM))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute input as float using current embedding (will update during training)
    def forward(Xb, embed):
        # Xb: (n, d) uint8
        # embed: (256, 1)
        Xf = embed[Xb.ravel()].reshape(n, d, EMBED_DIM)   # (n, d, 1)
        # Convolution with same padding (pad = L//2)
        pad = L // 2
        Xpad = np.pad(Xf, ((0,0), (pad,pad), (0,0)), mode='constant')
        # conv output: (n, d, K)
        out = np.zeros((n, d, K), np.float32)
        for k in range(K):
            for l in range(L):
                out[:, :, k] += Xpad[:, l:l+d, 0] * conv_w[k, l, 0]
        out += conv_b
        out = np.maximum(out, 0)  # ReLU
        # Global max pooling over time
        pooled = out.max(axis=1)   # (n, K)
        logits = pooled @ fc_w + fc_b
        return logits, out, pooled

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(n), y] -= 1.0
        grad /= n
        return loss, grad.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_bytes[idx]
            yy = y[idx]
            logits, conv_out, pooled = forward(Xb, embed)
            loss, grad_logits = softmax_cross_entropy(logits, yy)

            # Backprop
            # fc_w, fc_b
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T

            # ReLU + max pooling
            # grad_pooled is (batch, K). Need to route gradient to the max positions in conv_out.
            grad_conv_out = np.zeros_like(conv_out)
            # For each sample and filter, find max position(s) and add gradient there.
            # Since we used max pooling, we need argmax over time axis (axis=1).
            # conv_out shape (batch, d, K)
            max_pos = conv_out.argmax(axis=1)  # (batch, K)
            for b in range(len(idx)):
                for k in range(K):
                    pos = max_pos[b, k]
                    grad_conv_out[b, pos, k] = grad_pooled[b, k]

            # ReLU gradient
            grad_conv_out *= (conv_out > 0)

            # Convolution gradient
            # grad_conv_out: (batch, d, K)
            # Xpad: (batch, d+2*pad, 1)
            Xpad = np.pad(embed[Xb.ravel()].reshape(len(idx), d, 1), ((0,0), (pad,pad), (0,0)), mode='constant')
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for k in range(K):
                for l in range(L):
                    grad_conv_w[k, l, 0] = (Xpad[:, l:l+d, 0] * grad_conv_out[:, :, k]).sum()
            grad_conv_w += L2 * conv_w

            # Embedding gradient
            # Xpad comes from embedding of Xb. We need to accumulate gradients for each byte value.
            grad_embed = np.zeros_like(embed)
            # For each position in the padded input, the gradient flows from conv_out.
            # conv_out[b, t, k] = sum_l Xpad[b, t+l, 0] * conv_w[k, l, 0]
            # So dL/dXpad[b, t, 0] = sum_k sum_l grad_conv_out[b, t-l, k] * conv_w[k, l, 0]  (with appropriate bounds)
            # We can compute by looping over l.
            dXpad = np.zeros_like(Xpad)
            for l in range(L):
                # contribution from filter taps at offset l
                w = conv_w[:, l, 0]  # (K,)
                # grad_conv_out[:, :, k] contributes to Xpad[:, l:l+d, :]
                dXpad[:, l:l+d, 0] += grad_conv_out @ w
            # Now dXpad is gradient w.r.t padded embedded input. We need to map back to embedding table.
            # Xpad[:, pad:pad+d, 0] came from embed[Xb]. So we accumulate dXpad[:, pad:pad+d, 0] into grad_embed[Xb].
            dXpad_center = dXpad[:, pad:pad+d, 0]  # (batch, d)
            np.add.at(grad_embed, Xb.ravel(), dXpad_center.ravel())
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, save weights
    # Format: magic, d, K, L, EMBED_DIM, C
    # Then embed (256 * EMBED_DIM), conv_w (K * L * EMBED_DIM), conv_b (K), fc_w (K * C), fc_b (C)
    magic = 0x434F4E56  # 'CONV'
    embed_flat = embed.astype('<f4').ravel()
    conv_w_flat = conv_w.astype('<f4').ravel()
    conv_b = conv_b.astype('<f4')
    fc_w_flat = fc_w.astype('<f4').ravel()
    fc_b = fc_b.astype('<f4')
    header = struct.pack('<6i', magic, d, K, L, EMBED_DIM, C)
    out = header + embed_flat.tobytes() + conv_w_flat.tobytes() + conv_b.tobytes() + fc_w_flat.tobytes() + fc_b.tobytes()
    open(sys.argv[4], 'wb').write(out)

if __name__ == '__main__':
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], EMBED_DIM = hd[4], C = hd[5];
    if (d != 64 || EMBED_DIM != 1 || C != 2 || K <= 0 || L <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * (256 * EMBED_DIM + K * L * EMBED_DIM + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * EMBED_DIM;
    const float *conv_b = conv_w + K * L * EMBED_DIM;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc(sizeof(float) * (d + 2 * (L/2))); // padded embedded input
    float *conv_out = malloc(sizeof(float) * d * K);
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);
    int pad = L / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed and pad
        for (int t = 0; t < pad; t++) xpad[t] = 0.0f;
        for (int t = 0; t < d; t++) xpad[pad + t] = embed[xi[t]];
        for (int t = 0; t < pad; t++) xpad[pad + d + t] = 0.0f;

        // Convolution
        for (int kk = 0; kk < K; kk++) {
            const float *w = conv_w + kk * L;
            float b = conv_b[kk];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int l = 0; l < L; l++) {
                    sum += xpad[t + l] * w[l];
                }
                conv_out[t * K + kk] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling
        for (int kk = 0; kk < K; kk++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * K + kk];
                if (v > maxv) maxv = v;
            }
            pooled[kk] = maxv;
        }

        // Linear classifier
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += pooled[kk] * fc_w[kk * C + c];
            }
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