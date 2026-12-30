```hypothesis
Family: anocnn — a tiny 1D CNN with per-position z-scoring, 8 filters of kernel 3, ReLU, global max-pool, and a 2-class linear head.
Why: anomalies are local (spike, step, frequency glitch) in a 64-sample quantized sinusoid; a width-3 conv sees every local pattern, max-pool makes it translation-invariant, and the whole model is ~200 float32 weights → microsecond inference.
Failure signal: if dev accuracy ≤ 0.970 (label-linear territory) or instructions/item > 20k, the architecture is too heavy or the features insufficient.
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
SEED = 2027
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 60
FILTERS = 8
KERNEL = 3
PAD = 1  # same padding -> output length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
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

    # per-position z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    # split 80/20 for tuning
    split = int(0.8 * n)
    idx = rng.permutation(n)
    tr_idx, va_idx = idx[:split], idx[split:]
    Xtr, ytr = Xn[tr_idx], y[tr_idx]
    Xva, yva = Xn[va_idx], y[va_idx]
    ntr = Xtr.shape[0]

    # parameters
    # conv: (F, K) = (8, 3)
    Wc = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    # fc: (F, C) = (8, 2)
    Wf = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, 64)
        B = Xb.shape[0]
        # conv1d same padding
        xpad = np.pad(Xb, ((0,0),(PAD,PAD)), mode='constant')  # (B, 66)
        conv_out = np.zeros((B, FILTERS, 64), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, f, :] += xpad[:, k:k+64] * Wc[f, k]
        conv_out += bc.reshape(1, FILTERS, 1)
        h = np.maximum(conv_out, 0)  # ReLU
        # global max pool over time
        pooled = h.max(axis=2)  # (B, FILTERS)
        logits = pooled @ Wf + bf  # (B, C)
        return logits, h, pooled

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    best_acc = 0.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(ntr)
        for s in range(0, ntr, BATCH):
            idxb = order[s:s+BATCH]
            xb, yb = Xtr[idxb], ytr[idxb]
            B = xb.shape[0]

            logits, h, pooled = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)

            # gradients
            grad_Wf = pooled.T @ g + L2 * Wf
            grad_bf = g.sum(axis=0)
            grad_pooled = g @ Wf.T  # (B, F)
            grad_h = np.zeros_like(h)
            for b in range(B):
                for f in range(FILTERS):
                    tmax = h[b, f].argmax()
                    grad_h[b, f, tmax] = grad_pooled[b, f]
            # conv gradients
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            xpad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_Wc[f, k] = (xpad[:, k:k+64] * grad_h[:, f, :]).sum() + L2 * Wc[f, k]
                grad_bc[f] = grad_h[:, f, :].sum()

            grads = [grad_Wc, grad_bc, grad_Wf, grad_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        logits_va, _, _ = forward(Xva)
        acc = (logits_va.argmax(axis=1) == yva).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # retrain on full data with best params as initialization (optional, but we just use best_params)
    Wc, bc, Wf, bf = best_params

    # export weights.bin
    # magic, d, FILTERS, C, then mu[64], sd[64], Wc[8*3], bc[8], Wf[8*2], bf[2] all float32 little-endian
    out = struct.pack("<4i", 0x414E4F43, d, FILTERS, C)  # 'ANOC' magic
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 8 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L*(64 + 64 + 8*3 + 8 + 8*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float*)(hd + 4);
    const float *sd = mu + 64;
    const float *Wc = sd + 64;
    const float *bc = Wc + 8*3;
    const float *Wf = bc + 8;
    const float *bf = Wf + 8*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[8][64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d same padding (kernel=3, pad=1)
        for (int f = 0; f < 8; f++) {
            const float *w = Wc + f*3;
            float b = bc[f];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                if (t > 0) sum += xn[t-1] * w[0];
                sum += xn[t] * w[1];
                if (t < 63) sum += xn[t+1] * w[2];
                conv_out[f][t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < 8; f++) {
            float m = conv_out[f][0];
            for (int t = 1; t < 64; t++) if (conv_out[f][t] > m) m = conv_out[f][t];
            pooled[f] = m;
        }

        // fc
        for (int c = 0; c < 2; c++) {
            float sum = bf[c];
            for (int f = 0; f < 8; f++) sum += pooled[f] * Wf[f*2 + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```