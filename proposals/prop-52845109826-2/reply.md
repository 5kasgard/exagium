```hypothesis
Family: label-cnn1d (1D convolution + global max-pooling on per-byte embeddings).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-step sequences. A small 1D CNN with kernel size 3 captures local motifs; global max-pooling makes it translation-invariant. Per-byte embeddings (4-d) keep parameters tiny (~5 KB). Expect higher accuracy than linear on dev; if dev accuracy ≤ linear, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN on per-byte embeddings with global max-pooling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x434E4E31) d E K Cout C
  float32 emb[256][E]
  float32 Wconv[Cout][E][K]
  float32 bconv[Cout]
  float32 Wfc[Cout][C]
  float32 bfc[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
E, K, COUT = 4, 3, 16          # embedding dim, kernel size, conv channels
MAGIC = 0x434E4E31             # 'CNN1'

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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Wc = (rng.uniform(-1, 1, (COUT, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    bc = np.zeros(COUT, np.float32)
    Wf = (rng.uniform(-1, 1, (COUT, C)) * math.sqrt(6.0 / COUT)).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [emb, Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute embedded sequence for all samples: (n, d, E)
    X_emb = emb[X]                       # (n, 64, 4)
    P = d - K + 1                        # 62 pooling positions

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_emb[idx]               # (b, 64, 4)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # Conv: (b, P, COUT)
            conv_out = np.zeros((b, P, COUT), np.float32)
            for c in range(COUT):
                for k in range(K):
                    conv_out[:, :, c] += x[:, k:k+P, :] @ Wc[c, :, k].T
            conv_out += bc
            h = np.maximum(conv_out, 0)          # ReLU
            pool = h.max(axis=1)                 # (b, COUT)
            logits = pool @ Wf + bf              # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)

            # Backward
            grad_pool = grad_logits @ Wf.T                    # (b, COUT)
            # Max-pooling gradient: route to argmax positions
            argmax_pos = h.argmax(axis=1)                     # (b, COUT)
            grad_h = np.zeros_like(h)
            for i in range(b):
                for c in range(COUT):
                    grad_h[i, argmax_pos[i, c], c] = grad_pool[i, c]
            grad_h *= (h > 0)                                 # ReLU

            # Gradients for Wc, bc
            grad_Wc = np.zeros_like(Wc)
            grad_bc = grad_h.sum(axis=(0, 1))
            for c in range(COUT):
                for k in range(K):
                    grad_Wc[c, :, k] = x[:, k:k+P, :].transpose(0, 2, 1) @ grad_h[:, :, c]
            grad_Wc = grad_Wc.astype(np.float32)
            grad_bc = grad_bc.astype(np.float32)

            # Gradient for embeddings
            grad_emb = np.zeros_like(emb)
            for k in range(K):
                x_slice = x[:, k:k+P, :].reshape(-1, E)       # (b*P, E)
                g_slice = grad_h[:, :, :].reshape(-1, COUT)   # (b*P, COUT)
                grad_emb_acc = x_slice.T @ g_slice @ Wc[:, :, k]   # (E, E) ??? wait
                # Actually: dL/demb = sum over c,k (dL/dh * Wc[c,:,k]) for each position
                # Better: accumulate per byte position
            # Let's compute emb gradient by looping over positions (d=64)
            grad_X_emb = np.zeros_like(x)
            for c in range(COUT):
                for k in range(K):
                    grad_X_emb[:, k:k+P, :] += grad_h[:, :, c:c+1] @ Wc[c, :, k:k+1].T
            # Now accumulate into emb
            for j in range(d):
                idxs = X[idx, j]
                np.add.at(grad_emb, idxs, grad_X_emb[:, j, :])
            grad_emb = grad_emb.astype(np.float32)

            # Gradients for Wf, bf
            grad_Wf = pool.T @ grad_logits
            grad_bf = grad_logits.sum(axis=0)
            grad_Wf = grad_Wf.astype(np.float32)
            grad_bf = grad_bf.astype(np.float32)

            grads = [grad_emb, grad_Wc, grad_bc, grad_Wf, grad_bf]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

    # Write weights.bin
    expected_size = 4*6 + 4*(256*E + COUT*E*K + COUT + COUT*C + C)
    out = struct.pack("<6i", MAGIC, d, E, K, COUT, C)
    out += emb.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    assert len(out) == expected_size, f"size {len(out)} != {expected_size}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format (little-endian):
 *   int32 magic(0x434E4E31), d, E, K, Cout, C
 *   float32 emb[256][E]
 *   float32 Wconv[Cout][E][K]
 *   float32 bconv[Cout]
 *   float32 Wfc[Cout][C]
 *   float32 bfc[C] */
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
    int d = hd[1], E = hd[2], K = hd[3], COUT = hd[4], C = hd[5];
    if (d != 64 || E != 4 || K != 3 || COUT != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L*E + (long)COUT*E*K + COUT + (long)COUT*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *Wc = emb + 256L * E;
    const float *bc = Wc + (long)COUT * E * K;
    const float *Wf = bc + COUT;
    const float *bf = Wf + (long)COUT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - K + 1) * COUT * sizeof(float));
    float *pool = malloc(COUT * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            for (int ee = 0; ee < E; ee++) x_emb[j * E + ee] = e[ee];
        }

        // Conv1D + ReLU
        int P = d - K + 1;
        for (int c = 0; c < COUT; c++) {
            const float *wc = Wc + c * E * K;
            for (int p = 0; p < P; p++) {
                float sum = bc[c];
                for (int kk = 0; kk < K; kk++) {
                    const float *xp = x_emb + (p + kk) * E;
                    for (int ee = 0; ee < E; ee++) sum += xp[ee] * wc[kk * E + ee];
                }
                conv_out[p * COUT + c] = sum > 0 ? sum : 0;
            }
        }

        // Global max-pool
        for (int c = 0; c < COUT; c++) {
            float mx = -1e30f;
            for (int p = 0; p < P; p++) {
                float v = conv_out[p * COUT + c];
                if (v > mx) mx = v;
            }
            pool[c] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int u = 0; u < COUT; u++) sum += pool[u] * Wf[u * C + c];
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