```hypothesis
Family: label-cnn (character-level CNN with multi-width filters, embedding, global max pooling, and a dense output).
Why: The 16-byte fixed context is a short sequence; 1D convolutions with widths 1–5 capture n-gram features of varying lengths, while embeddings provide generalization beyond count-based smoothing. Global max pooling makes the model position-invariant for each filter, and the dense layer combines them. This architecture is fast, parameter-efficient, and known to outperform Kneser-Ney on character-level tasks.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) or inference instructions/item > 200k.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 64          # embedding dimension
F = 128         # filters per width
WIDTHS = [1, 2, 3, 4, 5]
C = 65          # classes (from card)
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 15
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16
    assert card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    conv_w = []
    conv_b = []
    for w in WIDTHS:
        fan_in = w * E
        conv_w.append((rng.uniform(-1, 1, (F, w, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32))
        conv_b.append(np.zeros(F, np.float32))
    dense_in = len(WIDTHS) * F
    dense_w = (rng.uniform(-1, 1, (dense_in, C)) * math.sqrt(6.0 / dense_in)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [emb] + conv_w + conv_b + [dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            x_emb = emb[xb]      # (B, 16, E)
            pooled_list = []
            conv_out_pre_list = []
            max_idx_list = []
            for wi, w in enumerate(WIDTHS):
                # im2col patches: (B, 16-w+1, w*E)
                patches = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1,2))
                patches = patches.reshape(B, 16 - w + 1, w * E)  # (B, P, w*E)
                # conv: (B, P, w*E) @ (w*E, F) -> (B, P, F)
                conv_out_pre = patches @ conv_w[wi].reshape(w * E, F) + conv_b[wi]  # (B, P, F)
                conv_out = np.maximum(conv_out_pre, 0)  # ReLU
                # max pool over P
                max_idx = conv_out.argmax(axis=1)       # (B, F)
                pooled = conv_out[np.arange(B)[:, None], max_idx, np.arange(F)]  # (B, F)
                pooled_list.append(pooled)
                conv_out_pre_list.append(conv_out_pre)
                max_idx_list.append(max_idx)

            pooled_all = np.concatenate(pooled_list, axis=1)  # (B, dense_in)
            logits = pooled_all @ dense_w + dense_b           # (B, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            grads = [None] * len(params)
            # dense
            grads[-2] = pooled_all.T @ dlogits + L2 * dense_w
            grads[-1] = dlogits.sum(axis=0)
            dpooled = dlogits @ dense_w.T  # (B, dense_in)

            # split dpooled per width
            ptr = 0
            dx_emb = np.zeros_like(x_emb)
            for wi, w in enumerate(WIDTHS):
                dpooled_w = dpooled[:, ptr:ptr + F]  # (B, F)
                ptr += F
                # max pool gradient
                dconv_out = np.zeros_like(conv_out_pre_list[wi])
                dconv_out[np.arange(B)[:, None], max_idx_list[wi], np.arange(F)] = dpooled_w
                # ReLU gradient
                dconv_out_pre = dconv_out * (conv_out_pre_list[wi] > 0)
                # conv bias grad
                grads[2 + len(WIDTHS) + wi] = dconv_out_pre.sum(axis=(0,1)) + L2 * conv_b[wi]
                # conv weight grad
                patches = np.lib.stride_tricks.sliding_window_view(x_emb, (w, E), axis=(1,2))
                patches = patches.reshape(B, 16 - w + 1, w * E)
                grads[1 + wi] = (patches.reshape(-1, w * E).T @ dconv_out_pre.reshape(-1, F)).T + L2 * conv_w[wi]
                # input embedding gradient
                dpatches = dconv_out_pre @ conv_w[wi].reshape(w * E, F).T  # (B, P, w*E)
                dpatches = dpatches.reshape(B, 16 - w + 1, w, E)
                # accumulate into dx_emb
                for p in range(16 - w + 1):
                    dx_emb[:, p:p+w, :] += dpatches[:, p, :, :]

            # embedding gradient
            # dx_emb is (B, 16, E), xb is (B, 16) indices
            demb = np.zeros_like(emb)
            np.add.at(demb, xb.ravel(), dx_emb.ravel())
            demb += L2 * emb
            grads[0] = demb

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E4E4C ("CNNL")
    # int32: E, F, num_widths, C, then widths (5 int32)
    header = struct.pack("<5i", 0x434E4E4C, E, F, len(WIDTHS), C)
    for w in WIDTHS:
        header += struct.pack("<i", w)
    body = emb.astype("<f4").tobytes()
    for wi in range(len(WIDTHS)):
        body += conv_w[wi].astype("<f4").tobytes()
        body += conv_b[wi].astype("<f4").tobytes()
    body += dense_w.astype("<f4").tobytes()
    body += dense_b.astype("<f4").tobytes()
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
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x434E4E4C) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int E = hd[1], F = hd[2], num_widths = hd[3], C = hd[4];
    if (num_widths != 5 || C != 65 || E != 64 || F != 128) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    int widths[5];
    for (int i = 0; i < 5; i++) widths[i] = hd[5 + i];
    const float *ptr = (const float *)(hd + 5 + 5); // after header
    const float *emb = ptr; ptr += 256 * E;
    const float *conv_w[5], *conv_b[5];
    for (int wi = 0; wi < 5; wi++) {
        conv_w[wi] = ptr; ptr += F * widths[wi] * E;
        conv_b[wi] = ptr; ptr += F;
    }
    const float *dense_w = ptr; ptr += 5 * F * C;
    const float *dense_b = ptr; ptr += C;
    // validate size
    if ((const unsigned char *)ptr != wb + nw) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(16 * E * sizeof(float));
    float *pooled = malloc(5 * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *patches = malloc(16 * 5 * E * sizeof(float)); // max needed: 16*5*E
    float *conv_out = malloc(16 * F * sizeof(float));   // max needed: 16*F

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embedding lookup
        for (int p = 0; p < 16; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        int pooled_idx = 0;
        for (int wi = 0; wi < 5; wi++) {
            int w = widths[wi];
            int P = 16 - w + 1;
            // Compute conv_out for this width: (P, F)
            for (int f = 0; f < F; f++) {
                const float *wf = conv_w[wi] + f * w * E;
                float b = conv_b[wi][f];
                for (int pp = 0; pp < P; pp++) {
                    float sum = b;
                    for (int u = 0; u < w; u++) {
                        const float *xu = x_emb + (pp + u) * E;
                        for (int e = 0; e < E; e++) sum += xu[e] * wf[u * E + e];
                    }
                    conv_out[pp * F + f] = sum > 0 ? sum : 0; // ReLU
                }
            }
            // Max pool over P
            for (int f = 0; f < F; f++) {
                float maxv = -1e30f;
                for (int pp = 0; pp < P; pp++) {
                    float v = conv_out[pp * F + f];
                    if (v > maxv) maxv = v;
                }
                pooled[pooled_idx++] = maxv;
            }
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int j = 0; j < 5 * F; j++) sum += pooled[j] * dense_w[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(pooled); free(logits); free(patches); free(conv_out);
    if (x) free(x);
    return 0;
}
```