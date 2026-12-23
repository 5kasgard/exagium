```hypothesis
Family: label-cnn1d (tiny 1D CNN with shared byte embeddings). The anomalies are local temporal patterns (spike, level shift, frequency change) that logistic regression on per-position z-scores cannot capture jointly. A width-3 convolution over learned byte embeddings detects these motifs; global max-pooling gives translation invariance. With D=4, F=8 it has ~1.2k params and should beat linear on dev accuracy. If dev accuracy <= label-linear, the family does not justify its complexity.
```
```python
"""label-cnn1d: tiny 1D CNN with shared byte embeddings for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared embedding (256->D), Conv1D(kernel=3, F filters, ReLU), GlobalMaxPool, Linear(F->C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

D, K, F = 4, 3, 8          # embedding dim, kernel size, num filters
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
    C = card["classes"]
    n, L = X.shape                    # L = 64
    rng = np.random.default_rng(SEED)

    # params: E(256,D), W_conv(K,D,F), b_conv(F), W_fc(F,C), b_fc(C)
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    Wc = (rng.normal(0, math.sqrt(2.0/(K*D)), (K, D, F))).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wf = (rng.normal(0, math.sqrt(2.0/F), (F, C))).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [E, Wc, bc, Wf, bf]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x_idx):
        # x_idx: (B, L) uint8 -> logits (B, C)
        B = x_idx.shape[0]
        # Embedding lookup: (B, L, D)
        emb = E[x_idx]                         # (B, L, D)
        # Conv1D valid: (B, L-K+1, F)
        conv_out = np.zeros((B, L - K + 1, F), np.float32)
        for i in range(K):
            conv_out += emb[:, i:i+L-K+1, :] @ Wc[i]   # (B, L-K+1, D) @ (D, F) -> (B, L-K+1, F)
        conv_out += bc
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global max pool over time: (B, F)
        pooled = conv_out.max(axis=1)
        # FC: (B, C)
        logits = pooled @ Wf + bf
        return logits, emb, conv_out, pooled

    def backward(x_idx, y_true, logits, emb, conv_out, pooled):
        B = x_idx.shape[0]
        # dlogits: (B, C)
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(B), y_true] -= 1.0
        dlogits = (P / B).astype(np.float32)

        # FC grads
        dWf = pooled.T @ dlogits + L2 * Wf
        dbf = dlogits.sum(axis=0)
        dpooled = dlogits @ Wf.T                      # (B, F)

        # Max-pool backward: route gradient to max positions
        dconv = np.zeros_like(conv_out)
        max_pos = conv_out.argmax(axis=1)             # (B, F)
        for b in range(B):
            for f in range(F):
                dconv[b, max_pos[b, f], f] = dpooled[b, f]

        # ReLU backward
        dconv[conv_out <= 0] = 0

        # Conv backward
        dWc = np.zeros_like(Wc)
        dbc = dconv.sum(axis=(0,1))
        demb = np.zeros_like(emb)
        for i in range(K):
            # dWc[i] = emb[:, i:i+L-K+1, :].transpose(0,2,1) @ dconv[:, :, :] summed over batch
            # emb slice: (B, L-K+1, D), dconv: (B, L-K+1, F)
            dWc[i] = np.sum(emb[:, i:i+L-K+1, :, None] * dconv[:, :, None, :], axis=(0,1)) + L2 * Wc[i]
            demb[:, i:i+L-K+1, :] += dconv @ Wc[i].T

        # Embedding backward: scatter-add
        dE = np.zeros_like(E)
        np.add.at(dE, x_idx.ravel(), demb.ravel())

        return [dE, dWc, dbc, dWf, dbf]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, emb, conv_out, pooled = forward(xb)
            grads = backward(xb, yb, logits, emb, conv_out, pooled)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, L, D, K, F, C; then E, Wc, bc, Wf, bf (all float32 LE)
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<6i", magic, L, D, K, F, C)
    blob = (E.astype("<f4").tobytes() +
            Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wf.astype("<f4").tobytes() +
            bf.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x434E4E31), L, D, K, F, C (int32 each), then
 *   E[256*D], Wc[K*D*F], bc[F], Wf[F*C], bf[C] (all float32 LE). */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int L = hd[1], D = hd[2], K = hd[3], F = hd[4], C = hd[5];
    long expected = 24L + 4L * (256L*D + K*D*F + F + F*C + C);
    if (C != 2 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += 256 * D;
    const float *Wc = p; p += K * D * F;
    const float *bc = p; p += F;
    const float *Wf = p; p += F * C;
    const float *bf = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers: emb[L][D], conv[L-K+1][F], pooled[F], logits[C]
    float *emb = malloc(sizeof(float) * L * D);
    float *conv = malloc(sizeof(float) * (L - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = E + xi[t] * D;
            memcpy(emb + t * D, e, D * sizeof(float));
        }

        // Conv1D valid + ReLU
        int T = L - K + 1;
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb + (t + kk) * D;
                    const float *w = Wc + (kk * D + 0) * F + f; // Wc[kk, :, f]
                    for (int d = 0; d < D; d++) sum += e[d] * w[d * F];
                }
                conv[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv[f];
            for (int t = 1; t < T; t++) {
                float v = conv[t * F + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wf[f * C + c];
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