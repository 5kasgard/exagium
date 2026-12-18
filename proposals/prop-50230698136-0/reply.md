```hypothesis
Family: label-cnn1d. A tiny 1D convolutional net: byte embeddings (256→4), 8 filters of kernel 3, global average pooling, linear 8→2. Captures local temporal patterns (spikes, steps, frequency shifts) better than linear per-position tables, with ~1.1k parameters. If dev accuracy ≤ label-linear or latency > 2×, the family fails.
```
```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (chosen on last 20% of train.in, then retrained on all)
E, F, K, C = 4, 8, 3, 2          # embedding, filters, kernel, classes
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: first 80% train, last 20% validation (by file order)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    Wc  = (rng.normal(0, math.sqrt(2.0/(E*K)), (F, E, K))).astype(np.float32)
    bc  = np.zeros(F, np.float32)
    Wl  = (rng.normal(0, math.sqrt(2.0/F), (F, C))).astype(np.float32)
    bl  = np.zeros(C, np.float32)
    params = [emb, Wc, bc, Wl, bl]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb, training=True):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # embedding lookup
        x = emb[Xb]                     # (B, d, E)
        # conv1d with padding=1 (zero pad)
        xp = np.pad(x, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
        out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += xp[:, k:k+d, :] @ Wc[f, :, k]
        out += bc
        out = np.maximum(out, 0)        # ReLU
        # global average pooling
        gap = out.mean(axis=1)          # (B, F)
        logits = gap @ Wl + bl          # (B, C)
        return logits, (x, out, gap)

    def loss_grad(logits, yb):
        # softmax + cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    def backward(grad_logits, cache, Xb):
        x, conv_out, gap = cache
        B = Xb.shape[0]
        # linear grad
        dWl = gap.T @ grad_logits
        dbl = grad_logits.sum(axis=0)
        dgap = grad_logits @ Wl.T
        # gap grad
        dout = dgap[:, None, :] / d     # (B, 1, F) -> broadcast to (B, d, F)
        # ReLU grad
        dout[conv_out == 0] = 0
        # conv grad
        dWc = np.zeros_like(Wc)
        dbc = dout.sum(axis=(0,1))
        dxp = np.zeros((B, d+2, E), np.float32)
        for f in range(F):
            for k in range(K):
                dWc[f, :, k] = xp[:, k:k+d, :].transpose(0,2,1) @ dout[:, :, f]
                dxp[:, k:k+d, :] += np.einsum('bi,ij->bij', dout[:, :, f], Wc[f, :, k])
        # embedding grad (remove padding)
        dx = dxp[:, 1:-1, :]            # (B, d, E)
        # scatter-add into emb gradient
        demb = np.zeros_like(emb)
        np.add.at(demb, Xb, dx)
        # L2
        dWc += L2 * Wc; dbc += L2 * bc
        dWl += L2 * Wl; dbl += L2 * bl
        demb += L2 * emb
        return [demb, dWc, dbc, dWl, dbl]

    xp = np.pad(emb[X_tr[:1]], ((0,0),(1,1),(0,0)), mode='constant')  # dummy for shape

    best_acc, best_params = -1, None
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward(grad_logits, cache, Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        logits_va, _ = forward(X_va)
        acc = (logits_va.argmax(1) == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # retrain on all data with same number of epochs (using best_params as init)
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward(grad_logits, cache, Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb, Wc, bc, Wl, bl = params
    # write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<6I", magic, d, E, F, K, C)
    body = (emb.astype("<f4").tobytes() +
            Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wl.astype("<f4").tobytes() +
            bl.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 4 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24 + 4L*(256*E + F*E*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 6);
    const float *Wc = emb + 256*E;
    const float *bc = Wc + F*E*K;
    const float *Wl = bc + F;
    const float *bl = Wl + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(d * F * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embedding lookup + conv1d (padding=1) */
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int tp = t + kk - 1;              // padding=1
                    if (tp >= 0 && tp < d) {
                        const float *e2 = emb + xi[tp] * E;
                        const float *w = Wc + (f*E + 0)*K + kk;
                        for (int ee = 0; ee < E; ee++) sum += e2[ee] * w[ee];
                    }
                }
                conv_out[t*F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[t*F + f];
            gap[f] = s / d;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float s = bl[c];
            for (int f = 0; f < F; f++) s += gap[f] * Wl[f*C + c];
            logits[c] = s;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```