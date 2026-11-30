```hypothesis
A tiny 1D convolutional network with byte embeddings (E=8) and 16 filters of kernel 3
captures local n-gram patterns better than a linear model. The model has ~3.5k parameters,
trains in seconds, and runs at ~1.5k instructions/item. If dev accuracy ≤ 0.34 or
inference cost > 3k Ir/item, the family does not justify its complexity.
```
```python
"""label-conv1d: 1D conv over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters (chosen on tuning split, then fixed)
E = 8          # embedding dimension
F = 16         # number of convolution filters
K = 3          # kernel size (odd, padding = K//2)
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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # --- parameters ---
    # embedding: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv weight: F x E x K
    Wc = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # linear: C x F
    Wl = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [emb, Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pad = K // 2
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (b, d)
            yb = y[idx]                 # (b,)
            b = xb.shape[0]

            # forward
            # embed: (b, d, E)
            x_emb = emb[xb]             # (b, d, E)
            # conv1d with padding: (b, d, F)
            h = np.zeros((b, d, F), np.float32)
            for i in range(d):
                lo = max(0, i - pad)
                hi = min(d, i + pad + 1)
                # x_emb[:, lo:hi, :] -> (b, kh, E)
                # Wc[:, :, (K - (hi-lo)):] ? simpler: loop over kernel
                for ki in range(K):
                    pos = i - pad + ki
                    if 0 <= pos < d:
                        h[:, i, :] += x_emb[:, pos, :] @ Wc[:, :, ki].T
            h += bc
            h = np.maximum(h, 0)        # ReLU
            # global max pool over d -> (b, F)
            h_pool = h.max(axis=1)
            # linear
            logits = h_pool @ Wl.T + bl # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = probs / b      # (b, C)

            # backward
            # linear
            grad_Wl = grad_logits.T @ h_pool + L2 * Wl   # (C, F)
            grad_bl = grad_logits.sum(axis=0)            # (C,)
            grad_h_pool = grad_logits @ Wl               # (b, F)

            # max pool backward: route gradient to max positions
            grad_h = np.zeros_like(h)
            for i in range(d):
                mask = (h[:, i, :] == h_pool[:, None, :])  # (b, F) bool
                grad_h[:, i, :] += grad_h_pool * mask

            # ReLU
            grad_h[h <= 0] = 0

            # conv backward
            grad_Wc = np.zeros_like(Wc)
            grad_bc = grad_h.sum(axis=(0, 1))           # (F,)
            grad_x_emb = np.zeros_like(x_emb)
            for i in range(d):
                for ki in range(K):
                    pos = i - pad + ki
                    if 0 <= pos < d:
                        grad_Wc[:, :, ki] += grad_h[:, i, :].T @ x_emb[:, pos, :]
                        grad_x_emb[:, pos, :] += grad_h[:, i, :] @ Wc[:, :, ki]

            # embedding backward
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_Wc, grad_bc, grad_Wl, grad_bl]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- save weights ---
    # magic: 0x434E5631 ("CNV1")
    # int32: d, E, F, K, C
    # float32: emb[256*E], Wc[F*E*K], bc[F], Wl[C*F], bl[C]
    header = struct.pack("<5i", 0x434E5631, d, E, F, K, C)
    blob = (emb.astype("<f4").tobytes() +
            Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wl.astype("<f4").tobytes() +
            bl.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E != 8 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (256L * E + F * E * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *Wc = p; p += F * E * K;
    const float *bc = p; p += F;
    const float *Wl = p; p += C * F;
    const float *bl = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float h[16][16];          // d x F
    float h_pool[16];         // F
    float logits[65];         // C
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed + conv1d with padding=1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = bc[f];
                for (int ki = 0; ki < K; ki++) {
                    int pos = t - 1 + ki;
                    if (pos >= 0 && pos < d) {
                        const float *e = emb + xi[pos] * E;
                        const float *w = Wc + (f * E + 0) * K + ki;
                        for (int e_i = 0; e_i < E; e_i++) acc += e[e_i] * w[e_i * K];
                    }
                }
                h[t][f] = acc > 0.0f ? acc : 0.0f;   // ReLU
            }
        }

        // global max pool over time
        for (int f = 0; f < F; f++) {
            float m = h[0][f];
            for (int t = 1; t < d; t++) if (h[t][f] > m) m = h[t][f];
            h_pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += h_pool[f] * Wl[c * F + f];
            logits[c] = acc;
        }

        // argmax
        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```