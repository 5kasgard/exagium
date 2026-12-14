```hypothesis
Family: label-conv1d — a tiny 1D convolutional net with embeddings, multiple filter widths (1–4), global max-pooling, and a linear output.  
Why: character-level LM benefits from local n-gram features; convolutions capture these with weight sharing, fewer parameters than a full MLP, and inference is fast (no large dense matmul).  
Failure signal: if dev accuracy ≤ 0.5157 (label‑kn) or instructions/item exceed label‑kn’s cost, the family does not meet the goal.
```

```python
"""label-conv1d: 1D CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embeddings (E=32) -> conv filters widths 1,2,3,4 (16 filters each) -> ReLU -> global max pool -> linear (65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

E = 32
WIDTHS = [1, 2, 3, 4]
F = 16          # filters per width
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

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

    # split last 20% for tuning (not used for hyperparams here, but kept for protocol)
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = []
    conv_b = []
    for w in WIDTHS:
        fan_in = w * E
        conv_w.append((rng.uniform(-1, 1, (F, w, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32))
        conv_b.append(np.zeros(F, np.float32))
    pooled_dim = F * len(WIDTHS)
    out_w = (rng.uniform(-1, 1, (pooled_dim, C)) * math.sqrt(6.0 / pooled_dim)).astype(np.float32)
    out_b = np.zeros(C, np.float32)

    params = [emb] + conv_w + conv_b + [out_w, out_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb, train=True):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # embed: (B, d, E)
        x_emb = emb[Xb]                       # (B, d, E)
        pooled = []
        for wi, w in enumerate(WIDTHS):
            W = conv_w[wi]    # (F, w, E)
            b = conv_b[wi]    # (F,)
            # valid convolution over time
            out_len = d - w + 1
            # im2col style: (B, out_len, w, E) -> (B, out_len, w*E)
            cols = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1,2)).reshape(B, out_len, w*E)
            # (B, out_len, w*E) @ (w*E, F) -> (B, out_len, F)
            scores = cols @ W.reshape(w*E, F).T + b   # (B, out_len, F)
            scores = np.maximum(scores, 0)            # ReLU
            # global max pool over time -> (B, F)
            pooled.append(scores.max(axis=1))
        cat = np.concatenate(pooled, axis=1)          # (B, pooled_dim)
        logits = cat @ out_w + out_b                  # (B, C)
        return logits, (x_emb, cols, scores, cat) if train else None

    def backward(cache, dlogits):
        x_emb, cols, scores, cat = cache
        B = dlogits.shape[0]
        # output layer
        dout_w = cat.T @ dlogits
        dout_b = dlogits.sum(axis=0)
        dcat = dlogits @ out_w.T
        # split per width
        dpooled = np.split(dcat, len(WIDTHS), axis=1)
        demb = np.zeros_like(emb)
        dconv_w = []
        dconv_b = []
        for wi, w in enumerate(WIDTHS):
            dp = dpooled[wi]                          # (B, F)
            # max pool backprop: need indices of max
            # recompute scores to find max indices
            W = conv_w[wi]
            b = conv_b[wi]
            out_len = d - w + 1
            cols_wi = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1,2)).reshape(B, out_len, w*E)
            scores_wi = cols_wi @ W.reshape(w*E, F).T + b
            scores_wi = np.maximum(scores_wi, 0)
            max_idx = scores_wi.argmax(axis=1)        # (B, F)
            # gradient wrt scores before pool
            dscores = np.zeros_like(scores_wi)
            for b_i in range(B):
                for f_i in range(F):
                    dscores[b_i, max_idx[b_i, f_i], f_i] = dp[b_i, f_i]
            # ReLU backprop
            dscores[scores_wi <= 0] = 0
            # gradient for conv weights and biases
            dconv_b.append(dscores.sum(axis=(0,1)))
            # dW = sum_b sum_t dscores[b,t,f] * cols[b,t,:]
            dW = np.zeros_like(W)
            for f_i in range(F):
                dW[f_i] = (dscores[:, :, f_i].T @ cols_wi).reshape(w, E)
            dconv_w.append(dW)
            # gradient wrt cols -> demb
            dcols = dscores @ W.reshape(w*E, F)       # (B, out_len, w*E)
            dcols = dcols.reshape(B, out_len, w, E)
            # scatter add to demb
            for t in range(out_len):
                demb[:, t:t+w, :] += dcols[:, t, :, :]
        # embedding gradient
        demb_flat = demb.reshape(-1, E)
        Xb_flat = Xb.ravel()
        np.add.at(demb, Xb_flat, demb_flat)
        # add L2
        demb += L2 * emb
        for i in range(len(WIDTHS)):
            dconv_w[i] += L2 * conv_w[i]
        dout_w += L2 * out_w
        return [demb] + dconv_w + dconv_b + [dout_w, dout_b]

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb)
            # softmax + cross entropy gradient
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            dlogits = probs / len(yb)
            grads = backward(cache, dlogits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic 'CNV1' = 0x31564E43
    magic = 0x31564E43
    header = struct.pack("<iiiii", magic, d, E, len(WIDTHS), F)
    for w in WIDTHS:
        header += struct.pack("<i", w)
    header += struct.pack("<i", C)
    out = header
    out += emb.astype("<f4").tobytes()
    for wi in range(len(WIDTHS)):
        out += conv_w[wi].astype("<f4").tobytes()
        out += conv_b[wi].astype("<f4").tobytes()
    out += out_w.astype("<f4").tobytes()
    out += out_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x31564E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], n_widths = hd[3], F = hd[4];
    int *widths = (int *)(hd + 5);
    int C = widths[n_widths];
    // pointer after header
    const float *p = (const float *)(widths + n_widths + 1);
    const float *emb = p; p += 256 * E;
    const float **conv_w = malloc(n_widths * sizeof(float *));
    const float **conv_b = malloc(n_widths * sizeof(float *));
    for (int wi = 0; wi < n_widths; wi++) {
        int w = widths[wi];
        conv_w[wi] = p; p += F * w * E;
        conv_b[wi] = p; p += F;
    }
    const float *out_w = p; p += F * n_widths * C;
    const float *out_b = p; p += C;
    // validate total size
    if ((const unsigned char *)p - wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // buffers
    float *x_emb = malloc(d * E * sizeof(float));
    float *pooled = malloc(F * n_widths * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    float *conv_out = malloc((d) * F * sizeof(float)); // max possible out_len * F

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }
        int pooled_idx = 0;
        for (int wi = 0; wi < n_widths; wi++) {
            int w = widths[wi];
            const float *W = conv_w[wi];
            const float *b = conv_b[wi];
            int out_len = d - w + 1;
            // for each filter, compute max over time
            for (int f = 0; f < F; f++) {
                float max_val = -1e30f;
                for (int t = 0; t < out_len; t++) {
                    float sum = b[f];
                    const float *wf = W + f * w * E;
                    for (int u = 0; u < w; u++) {
                        const float *xu = x_emb + (t + u) * E;
                        for (int e = 0; e < E; e++) {
                            sum += xu[e] * wf[u * E + e];
                        }
                    }
                    if (sum < 0) sum = 0; // ReLU
                    if (sum > max_val) max_val = sum;
                }
                pooled[pooled_idx++] = max_val;
            }
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = out_b[c];
            for (int k = 0; k < F * n_widths; k++) {
                sum += pooled[k] * out_w[k * C + c];
            }
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```