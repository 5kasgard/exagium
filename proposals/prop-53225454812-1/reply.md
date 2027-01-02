```hypothesis
Deep & Cross Network (DCN) for tabular data: learns explicit feature crosses efficiently via cross layers (x_{l+1} = x_0 * (w_l^T x_l + b_l) + x_l) combined with a deep MLP. On Adult's 14 mixed-type features (encoded as 256-value categorical), low-dimensional embeddings (E=8) plus 3 cross layers and 2 deep layers (32 units) should capture high-order interactions that linear models miss, while being far cheaper than GBT at inference (~5000 ops/item vs 7570). If dev accuracy ≤ 0.866 or instructions/item ≥ 7000, the approach fails.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori, no tuning split used)
E = 8          # embedding dim per feature
L = 3          # cross layers
M = 2          # deep layers
HIDDEN = 32    # deep hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: [d, 256, E]
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    # Cross layers: w [L, d*E], b [L, d*E]
    cross_w = (rng.normal(0, 0.01, (L, d * E))).astype(np.float32)
    cross_b = np.zeros((L, d * E), np.float32)

    # Deep layers: M layers, first input d*E -> HIDDEN, then HIDDEN -> HIDDEN
    deep_W = []
    deep_b = []
    deep_W.append((rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, HIDDEN))).astype(np.float32))
    deep_b.append(np.zeros(HIDDEN, np.float32))
    for _ in range(M - 1):
        deep_W.append((rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN))).astype(np.float32))
        deep_b.append(np.zeros(HIDDEN, np.float32))

    # Final: concat(cross_out, deep_out) -> C
    final_in = d * E + HIDDEN
    final_W = (rng.normal(0, math.sqrt(2.0 / final_in), (final_in, C))).astype(np.float32)
    final_b = np.zeros(C, np.float32)

    # Adam state
    params = [emb, cross_w, cross_b] + deep_W + deep_b + [final_W, final_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # [B, d]
            yb = y[idx]                # [B]
            B = len(idx)

            # Embedding lookup: [B, d, E]
            x_emb = emb[xb]            # uses uint8 indexing, safe 0-255
            x0 = x_emb.reshape(B, d * E)  # [B, d*E]

            # Cross network
            xl = x0.copy()
            for l in range(L):
                # w^T xl + b  -> [B]
                wx = (xl @ cross_w[l]) + cross_b[l]   # [B]
                # x0 * (wx[:,None]) + xl
                xl = x0 * wx[:, None] + xl

            cross_out = xl  # [B, d*E]

            # Deep network
            dl = x0
            for m in range(M):
                dl = dl @ deep_W[m] + deep_b[m]
                if m < M - 1:
                    dl = np.maximum(dl, 0)  # ReLU

            deep_out = dl  # [B, HIDDEN]

            # Concat and final
            concat = np.concatenate([cross_out, deep_out], axis=1)  # [B, final_in]
            logits = concat @ final_W + final_b  # [B, C]

            # Softmax cross-entropy gradient
            probs = softmax(logits)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B  # [B, C]

            # Backprop
            grad_final_W = concat.T @ grad_logits + L2 * final_W
            grad_final_b = grad_logits.sum(0)

            grad_concat = grad_logits @ final_W.T  # [B, final_in]

            grad_cross_out = grad_concat[:, :d*E]
            grad_deep_out = grad_concat[:, d*E:]

            # Deep backprop
            grad_dl = grad_deep_out
            grad_deep_W = []
            grad_deep_b = []
            for m in reversed(range(M)):
                if m == 0:
                    prev = x0
                else:
                    # need stored activations; recompute or store
                    pass
            # Recompute deep forward with storage
            deep_acts = [x0]
            dl = x0
            for m in range(M):
                dl = dl @ deep_W[m] + deep_b[m]
                if m < M - 1:
                    dl_pre = dl.copy()
                    dl = np.maximum(dl, 0)
                    deep_acts.append(dl_pre)  # pre-relu for backprop
                else:
                    deep_acts.append(dl)

            grad_dl = grad_deep_out
            for m in reversed(range(M)):
                if m < M - 1:
                    grad_dl = grad_dl * (deep_acts[m+1] > 0)
                grad_deep_W.append(deep_acts[m].T @ grad_dl + L2 * deep_W[m])
                grad_deep_b.append(grad_dl.sum(0))
                grad_dl = grad_dl @ deep_W[m].T
            grad_deep_W = list(reversed(grad_deep_W))
            grad_deep_b = list(reversed(grad_deep_b))

            # Cross backprop
            grad_xl = grad_cross_out
            grad_cross_w = []
            grad_cross_b = []
            # Need xl at each layer; recompute forward storing
            cross_xl = [x0]
            xl = x0
            for l in range(L):
                wx = (xl @ cross_w[l]) + cross_b[l]
                xl = x0 * wx[:, None] + xl
                cross_xl.append(xl)

            for l in reversed(range(L)):
                # xl = x0 * (xl_prev @ w + b) + xl_prev
                # grad_xl -> grad_xl_prev, grad_w, grad_b
                xl_prev = cross_xl[l]
                wx = (xl_prev @ cross_w[l]) + cross_b[l]  # [B]
                # dxl/dxl_prev = x0 * w^T + I
                grad_xl_prev = grad_xl * (x0 * cross_w[l][None, :]) + grad_xl
                grad_w = (xl_prev.T @ (grad_xl * x0)) + L2 * cross_w[l]
                grad_b = (grad_xl * x0).sum(0) + L2 * cross_b[l]
                grad_cross_w.append(grad_w)
                grad_cross_b.append(grad_b)
                grad_xl = grad_xl_prev
            grad_cross_w = list(reversed(grad_cross_w))
            grad_cross_b = list(reversed(grad_cross_b))

            # Embedding gradient
            # x0 = emb[xb].reshape(B, d*E)
            # grad_x0 = grad_xl (from cross) + grad_dl (from deep input)
            grad_x0 = grad_xl + grad_dl  # [B, d*E]
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # grad_x0[:, j*E:(j+1)*E] -> scatter to grad_emb[j, xb[:, j], :]
                gj = grad_x0[:, j*E:(j+1)*E]  # [B, E]
                idx_j = xb[:, j]              # [B] uint8
                np.add.at(grad_emb[j], idx_j, gj)
            grad_emb += L2 * emb

            # Assemble grads in same order as params
            grads = [grad_emb] + grad_cross_w + grad_cross_b + grad_deep_W + grad_deep_b + [grad_final_W, grad_final_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights for infer.c
    # Magic, d, E, L, M, HIDDEN, C
    header = struct.pack("<7i", 0x44434E31, d, E, L, M, HIDDEN, C)
    # emb [d, 256, E] -> flat
    emb_flat = emb.astype("<f4").tobytes()
    # cross_w [L, d*E], cross_b [L, d*E]
    cross_w_flat = cross_w.astype("<f4").tobytes()
    cross_b_flat = cross_b.astype("<f4").tobytes()
    # deep_W list, deep_b list
    deep_W_flat = b"".join(w.astype("<f4").tobytes() for w in deep_W)
    deep_b_flat = b"".join(b.astype("<f4").tobytes() for b in deep_b)
    # final_W [final_in, C], final_b [C]
    final_W_flat = final_W.astype("<f4").tobytes()
    final_b_flat = final_b.astype("<f4").tobytes()

    out = header + emb_flat + cross_w_flat + cross_b_flat + deep_W_flat + deep_b_flat + final_W_flat + final_b_flat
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
    if (nw < 28 || hd[0] != 0x44434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], L = hd[3], M = hd[4], HIDDEN = hd[5], C = hd[6];
    if (d <= 0 || E <= 0 || L <= 0 || M <= 0 || HIDDEN <= 0 || C <= 0 || C > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    int dE = d * E;
    int final_in = dE + HIDDEN;
    long expected = 28
        + 4L * d * 256 * E
        + 4L * L * dE
        + 4L * L * dE
        + 4L * dE * HIDDEN + 4L * HIDDEN
        + 4L * (M - 1) * HIDDEN * HIDDEN + 4L * (M - 1) * HIDDEN
        + 4L * final_in * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *emb = p; p += d * 256 * E;
    const float *cross_w = p; p += L * dE;
    const float *cross_b = p; p += L * dE;
    const float *deep_W0 = p; p += dE * HIDDEN;
    const float *deep_b0 = p; p += HIDDEN;
    const float *deep_W = p; p += (M - 1) * HIDDEN * HIDDEN;
    const float *deep_b = p; p += (M - 1) * HIDDEN;
    const float *final_W = p; p += final_in * C;
    const float *final_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x0 = malloc(sizeof(float) * dE);
    float *xl = malloc(sizeof(float) * dE);
    float *dl = malloc(sizeof(float) * HIDDEN);
    float *concat = malloc(sizeof(float) * final_in);
    float *scores = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * (dE > HIDDEN ? dE : HIDDEN));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // x0 = concat embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x0 + j * E, e, sizeof(float) * E);
        }

        // Cross network
        memcpy(xl, x0, sizeof(float) * dE);
        for (int l = 0; l < L; l++) {
            const float *w = cross_w + l * dE;
            const float *b = cross_b + l * dE;
            float wx = 0.0f;
            for (int m = 0; m < dE; m++) wx += xl[m] * w[m];
            wx += b[0]; // b is per-element, but formula uses scalar? DCN V1: b is vector, w^T x + b (vector)
            // Wait: original DCN: x_{l+1} = x_0 * (w_l^T x_l + b_l) + x_l where b_l is vector.
            // w_l^T x_l is scalar, b_l is vector -> element-wise add? No, paper: b_l is vector, w_l^T x_l is scalar, so x_0 * (scalar + b_l) element-wise.
            // Let's follow paper: out = x0 * (dot + b) + xl, where b is vector, dot is scalar.
            // But we stored b as vector [dE]. So:
            for (int m = 0; m < dE; m++) {
                float val = wx + b[m];
                xl[m] = x0[m] * val + xl[m];
            }
        }

        // Deep network
        // Layer 0: x0 -> HIDDEN
        for (int h = 0; h < HIDDEN; h++) {
            float sum = deep_b0[h];
            for (int m = 0; m < dE; m++) sum += x0[m] * deep_W0[m * HIDDEN + h];
            dl[h] = sum > 0 ? sum : 0.0f;
        }
        // Layers 1..M-1
        for (int layer = 1; layer < M; layer++) {
            const float *W = deep_W + (layer - 1) * HIDDEN * HIDDEN;
            const float *b = deep_b + (layer - 1) * HIDDEN;
            for (int h = 0; h < HIDDEN; h++) {
                float sum = b[h];
                for (int m = 0; m < HIDDEN; m++) sum += dl[m] * W[m * HIDDEN + h];
                tmp[h] = sum > 0 ? sum : 0.0f;
            }
            memcpy(dl, tmp, sizeof(float) * HIDDEN);
        }

        // Concat
        memcpy(concat, xl, sizeof(float) * dE);
        memcpy(concat + dE, dl, sizeof(float) * HIDDEN);

        // Final linear
        for (int c = 0; c < C; c++) {
            float sum = final_b[c];
            for (int m = 0; m < final_in; m++) sum += concat[m] * final_W[m * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```