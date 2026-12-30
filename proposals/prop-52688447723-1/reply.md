```hypothesis
Family: label-tconv (tiny 1D temporal convolution + global average pooling + linear).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear model on raw bytes cannot capture well. A few 1D filters of kernel 5 can detect these motifs; global average pooling makes the model translation-invariant and reduces parameters to ~80 weights. Training is a few epochs of Adam on 4000×64 samples (trivial CPU). If dev accuracy does not exceed label-linear by ≥1 pp, the hypothesis fails.
```

```python
"""label-tconv: tiny 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→8, kernel=5, stride=1, no padding) → ReLU →
GlobalAveragePool1d → Linear(8→2). Trained with Adam (lr=3e-3, L2=1e-4) for 100 epochs,
batch 64, deterministic seed 1. Weights exported as little-endian binary:
  magic(0x54434E56), d, C, OC, KS, mean[d], std[d], W_conv[OC][KS], b_conv[OC],
  W_lin[C][OC], b_lin[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 100
OC, KS = 8, 5          # output channels, kernel size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32)  # (n, d)

    # parameters
    rng = np.random.default_rng(SEED)
    Wc = (rng.uniform(-1, 1, (OC, KS)).astype(np.float32) * math.sqrt(6.0 / KS))
    bc = np.zeros(OC, np.float32)
    Wl = (rng.uniform(-1, 1, (C, OC)).astype(np.float32) * math.sqrt(6.0 / OC))
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):          # x: (B, d) → logits (B, C)
        B = x.shape[0]
        # conv1d: (B, d) → (B, OC, L) where L = d - KS + 1
        L = d - KS + 1
        h = np.zeros((B, OC, L), np.float32)
        for oc in range(OC):
            for k in range(KS):
                h[:, oc, :] += x[:, k:k+L] * Wc[oc, k]
            h[:, oc, :] += bc[oc]
        h = np.maximum(h, 0)                     # ReLU
        h = h.mean(axis=2)                       # global average pool → (B, OC)
        return h @ Wl.T + bl                     # (B, C)

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)                # (B, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits = forward(xb)
            g = softmax_grad(logits, yb)                     # (B, C)
            # grad Wl, bl
            h = np.maximum(
                np.stack([np.convolve(xb[b], Wc[oc], mode='valid') for b in range(xb.shape[0]) for oc in range(OC)]).reshape(xb.shape[0], OC, -1),
                0
            ).mean(axis=2)                                   # (B, OC)
            grad_Wl = g.T @ h + L2 * Wl
            grad_bl = g.sum(axis=0)
            # grad Wc, bc (backprop through pool and ReLU)
            # dh = g @ Wl  → (B, OC)
            dh = g @ Wl                                      # (B, OC)
            dh /= (d - KS + 1)                               # average pooling gradient
            dh = dh * (h > 0)                                # ReLU gradient
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for oc in range(OC):
                for k in range(KS):
                    grad_Wc[oc, k] = (xb[:, k:k+d-KS+1] * dh[:, oc:oc+1]).sum() + L2 * Wc[oc, k]
                grad_bc[oc] = dh[:, oc].sum()
            grads = [grad_Wc, grad_bc, grad_Wl, grad_bl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<5i", 0x54434E56, d, C, OC, KS)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tconv inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class (0 or 1). */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x54434E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], OC = (int)hd[3], KS = (int)hd[4];
    if (d <= 0 || C != 2 || OC <= 0 || KS <= 0 || KS > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int L = d - KS + 1;
    size_t expected = 20 + (size_t)d*4*2 + (size_t)OC*KS*4 + (size_t)OC*4 + (size_t)C*OC*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float*)(wb + 20);
    const float *sd   = mean + d;
    const float *Wc   = sd + d;
    const float *bc   = Wc + (size_t)OC*KS;
    const float *Wl   = bc + OC;
    const float *bl   = Wl + (size_t)C*OC;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];               /* d ≤ 64 per task */
    float conv[8][64];          /* OC ≤ 8, L ≤ 60 */
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / sd[j];
        /* conv1d + ReLU */
        for (int oc = 0; oc < OC; oc++) {
            for (int p = 0; p < L; p++) {
                float acc = bc[oc];
                for (int kk = 0; kk < KS; kk++) acc += xn[p+kk] * Wc[oc*KS + kk];
                conv[oc][p] = acc > 0.0f ? acc : 0.0f;
            }
            /* global average pool */
            float sum = 0.0f;
            for (int p = 0; p < L; p++) sum += conv[oc][p];
            pooled[oc] = sum / L;
        }
        /* linear */
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int oc = 0; oc < OC; oc++) acc += pooled[oc] * Wl[c*OC + oc];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```