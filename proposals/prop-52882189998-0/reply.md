```hypothesis
The anomaly task involves detecting local perturbations (spikes, level shifts, frequency changes) in a smooth 64‑sample sinusoid. A linear model cannot capture the temporal context of these patterns. A tiny 1D CNN with byte embeddings, a width‑3 convolution (16 filters), global average pooling, and a linear head will learn local motifs and should surpass label‑linear accuracy. If dev accuracy does not improve by ≥1% over label‑linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E, K, F = 4, 3, 16          # embedding dim, kernel size, num filters
MAGIC = 0x434E4E31           # "CNN1"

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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    Wc = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wl = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [emb, Wc, bc, Wl, bl]
    shapes = [p.shape for p in params]
    flat = np.concatenate([p.ravel() for p in params])
    m = np.zeros_like(flat); v = np.zeros_like(flat)
    t = 0

    def forward_batch(Xb):
        # Xb: (b, d) uint8
        bsz = Xb.shape[0]
        # embedding lookup
        emb_seq = emb[Xb]                     # (b, d, E)
        # padding for same convolution
        pad = K // 2
        emb_pad = np.pad(emb_seq, ((0,0),(pad,pad),(0,0)), mode='constant')
        # convolution
        conv_out = np.zeros((bsz, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += emb_pad[:, k:k+d, :] @ Wc[f, :, k].T
        conv_out += bc
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global average pooling
        pooled = conv_out.mean(axis=1)         # (b, F)
        # linear
        logits = pooled @ Wl.T + bl            # (b, C)
        return logits, pooled, conv_out, emb_seq, emb_pad

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)                 # (b, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, emb_seq, emb_pad = forward_batch(Xb)
            g = loss_grad(logits, yb)          # (b, C)

            # gradients
            g_Wl = g.T @ pooled                # (C, F)
            g_bl = g.sum(axis=0)               # (C,)
            g_pooled = g @ Wl                  # (b, F)
            g_conv = g_pooled[:, None, :] / d  # (b, 1, F)
            g_conv *= (conv_out > 0)           # ReLU mask

            g_bc = g_conv.sum(axis=(0,1))      # (F,)
            g_Wc = np.zeros_like(Wc)           # (F, E, K)
            g_emb_pad = np.zeros_like(emb_pad) # (b, d+2*pad, E)

            for f in range(F):
                for k in range(K):
                    # Wc[f,:,k] gradient: emb_pad[:,k:k+d,:]^T @ g_conv[:,:,f]
                    g_Wc[f, :, k] = emb_pad[:, k:k+d, :].transpose(0,2,1) @ g_conv[:, 0, f]
                    # emb_pad gradient
                    g_emb_pad[:, k:k+d, :] += g_conv[:, 0:1, f] @ Wc[f, :, k][None, :]

            # embedding gradient (accumulate from padded positions)
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, Xb.ravel(), g_emb_pad[:, pad:pad+d, :].reshape(-1, E))

            # L2 regularization
            g_Wl += L2 * Wl
            g_Wc += L2 * Wc
            g_emb += L2 * emb

            # Adam update
            grads_flat = np.concatenate([g_emb.ravel(), g_Wc.ravel(), g_bc.ravel(), g_Wl.ravel(), g_bl.ravel()])
            t += 1
            m = 0.9 * m + 0.1 * grads_flat
            v = 0.999 * v + 0.001 * grads_flat * grads_flat
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            flat -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # unpack back
            off = 0
            for i, p in enumerate(params):
                sz = p.size
                p[:] = flat[off:off+sz].reshape(shapes[i])
                off += sz

    # pack weights
    out = struct.pack("<6i", MAGIC, d, E, K, F, C)
    out += emb.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || E != 4 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24 + 4L * (256L * E + (long)F * E * K + F + (long)C * F + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *Wc = p; p += F * E * K;
    const float *bc = p; p += F;
    const float *Wl = p; p += C * F;
    const float *bl = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(emb_seq + t * E, e, E * sizeof(float));
        }

        // convolution with padding=1 (K=3)
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + f * E * K;
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - 1;
                    if (src >= 0 && src < d) {
                        const float *es = emb_seq + src * E;
                        for (int e = 0; e < E; e++) sum += es[e] * wf[kk * E + e];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wl[c * F + f];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```