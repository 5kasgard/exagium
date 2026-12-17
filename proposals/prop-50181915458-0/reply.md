```hypothesis
Family: label-conv1d (1D convolution on shared byte embeddings)
Why: The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A small 1D CNN with shared embeddings can capture local temporal structure that position-wise linear models miss, while staying extremely fast at inference (no per-position tables, ~5k parameters). The model uses a shared embedding (256×16), a kernel-5 convolution (16 channels, ReLU), global average pooling, and a linear head. This should beat label-linear on accuracy because anomalies are local temporal events; it matches or beats its cost because the embedding is shared and convolution is a tight loop.
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ label-linear (≈2.5k), the hypothesis is wrong.
```

```python
"""label-conv1d: 1D CNN on shared byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: Embedding(256,16) -> Conv1d(kernel=5, in=16, out=16, bias) -> ReLU -> GlobalAvgPool -> Linear(16,2) -> logits.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file format (little-endian):
  uint32 magic=0x434E5631 ("CNV1")
  int32  d=64, emb_dim=16, kernel=5, out_ch=16, C=2
  float32 E[256*emb_dim]
  float32 W_conv[out_ch * emb_dim * kernel]  (stored as [out_ch][kernel][emb_dim] for sequential access)
  float32 b_conv[out_ch]
  float32 W_fc[C * out_ch]
  float32 b_fc[C]
"""
import json, math, struct, sys

import numpy as np

EMB_DIM = 16
KERNEL = 5
OUT_CH = 16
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
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Parameters
    E = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (OUT_CH, KERNEL, EMB_DIM)) * math.sqrt(6.0 / (EMB_DIM * KERNEL))).astype(np.float32)
    b_conv = np.zeros(OUT_CH, np.float32)
    W_fc = (rng.uniform(-1, 1, (C, OUT_CH)) * math.sqrt(6.0 / OUT_CH)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [E, W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute embedded sequences for all samples: (n, d, EMB_DIM)
    X_emb = E[X]  # (n, 64, 16)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_emb[idx]  # (b, 64, 16)
            yb = y[idx]
            b = len(yb)

            # Forward
            # Conv: (b, 64, 16) -> (b, 60, 16)  (no padding, stride 1)
            conv_out = np.zeros((b, d - KERNEL + 1, OUT_CH), np.float32)
            for oc in range(OUT_CH):
                # xb: (b, 64, 16), W_conv[oc]: (5, 16)
                # We can do a loop over kernel positions for simplicity (vectorized over batch and channels)
                # Actually, use einsum for clarity; numpy's einsum is fast enough for these sizes.
                # conv_out[:, :, oc] = np.einsum('bti,kio->btk', xb, W_conv[oc])? Wait shapes.
                # W_conv[oc] is (5, 16). We want for each batch, each output position t: sum_{k,i} xb[b, t+k, i] * W_conv[oc, k, i]
                # Using a loop over kernel for speed and memory:
                acc = np.zeros((b, d - KERNEL + 1), np.float32)
                for k in range(KERNEL):
                    acc += xb[:, k:k + d - KERNEL + 1, :] @ W_conv[oc, k, :]
                conv_out[:, :, oc] = acc
            conv_out += b_conv
            h = np.maximum(conv_out, 0)  # ReLU
            pooled = h.mean(axis=1)  # (b, OUT_CH)
            logits = pooled @ W_fc.T + b_fc  # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = (probs / b).astype(np.float32)

            # Backward
            grad_pooled = grad_logits @ W_fc  # (b, OUT_CH)
            grad_W_fc = grad_logits.T @ pooled + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            grad_h = grad_pooled[:, None, :] / (d - KERNEL + 1)  # (b, 1, OUT_CH) broadcast
            grad_h = grad_h * (conv_out > 0)  # ReLU grad

            grad_b_conv = grad_h.sum(axis=(0, 1))
            grad_W_conv = np.zeros_like(W_conv)
            grad_E = np.zeros_like(E)
            # grad_xb will accumulate into grad_E via scatter-add
            grad_xb = np.zeros_like(xb)

            for oc in range(OUT_CH):
                gh = grad_h[:, :, oc]  # (b, 60)
                for k in range(KERNEL):
                    x_slice = xb[:, k:k + d - KERNEL + 1, :]  # (b, 60, 16)
                    # grad_W_conv[oc, k, :] = x_slice.reshape(-1, 16).T @ gh.reshape(-1) / b? Wait, we already divided by b in grad_logits.
                    # Actually, grad_logits already has 1/b factor. So:
                    grad_W_conv[oc, k, :] = x_slice.transpose(0, 2, 1).reshape(b * EMB_DIM, -1) @ gh.reshape(-1)  # (16, 60) @ (60,) -> (16,)
                    # But careful: x_slice is (b, 60, 16), gh is (b, 60). We want sum_{b,t} x_slice[b,t,i] * gh[b,t]
                    # So: grad_W_conv[oc, k, i] = sum_{b,t} x_slice[b,t,i] * gh[b,t]
                    # Vectorized:
                    grad_W_conv[oc, k, :] = (x_slice * gh[:, :, None]).sum(axis=(0, 1))
                    # grad_xb contribution:
                    grad_xb[:, k:k + d - KERNEL + 1, :] += gh[:, :, None] * W_conv[oc, k, :]

            # Scatter grad_xb into grad_E using X indices
            # X[idx] is (b, 64) uint8. We need to add grad_xb[b, t, :] to grad_E[X[idx][b, t], :]
            # Use np.add.at for deterministic accumulation
            np.add.at(grad_E, X[idx].ravel(), grad_xb.reshape(-1, EMB_DIM))
            grad_E += L2 * E

            grads = [grad_E, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E5631
    out = struct.pack("<6i", magic, d, EMB_DIM, KERNEL, OUT_CH, C)
    out += E.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x434E5631
 *   int32 d, emb_dim, kernel, out_ch, C
 *   float E[256*emb_dim]
 *   float W_conv[out_ch * kernel * emb_dim]  // stored as [out_ch][kernel][emb_dim]
 *   float b_conv[out_ch]
 *   float W_fc[C * out_ch]
 *   float b_fc[C]
 */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], kernel = hd[3], out_ch = hd[4], C = hd[5];
    if (d != 64 || emb_dim != 16 || kernel != 5 || out_ch != 16 || C != 2) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    long expected = 24 + 4L * (256L * emb_dim + (long)out_ch * kernel * emb_dim + out_ch + (long)C * out_ch + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 6);
    const float *W_conv = E + 256L * emb_dim;
    const float *b_conv = W_conv + (long)out_ch * kernel * emb_dim;
    const float *W_fc = b_conv + out_ch;
    const float *b_fc = W_fc + (long)C * out_ch;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * emb_dim);
    float *conv_out = malloc(sizeof(float) * (d - kernel + 1) * out_ch);
    float *pooled = malloc(sizeof(float) * out_ch);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = E + (long)xi[t] * emb_dim;
            memcpy(emb + (long)t * emb_dim, e, sizeof(float) * emb_dim);
        }

        // Convolution + ReLU
        int conv_len = d - kernel + 1;
        for (int oc = 0; oc < out_ch; oc++) {
            const float *wc = W_conv + ((long)oc * kernel + 0) * emb_dim;
            for (int t = 0; t < conv_len; t++) {
                float sum = b_conv[oc];
                for (int kk = 0; kk < kernel; kk++) {
                    const float *w = W_conv + ((long)oc * kernel + kk) * emb_dim;
                    const float *in = emb + (long)(t + kk) * emb_dim;
                    for (int c = 0; c < emb_dim; c++) sum += in[c] * w[c];
                }
                conv_out[(long)t * out_ch + oc] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int oc = 0; oc < out_ch; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < conv_len; t++) sum += conv_out[(long)t * out_ch + oc];
            pooled[oc] = sum / conv_len;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int oc = 0; oc < out_ch; oc++) sum += pooled[oc] * W_fc[(long)c * out_ch + oc];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pooled); free(logits);
    return 0;
}
```