```hypothesis
A tiny 1D CNN (8 filters, kernel=3, ReLU, global max-pool, linear) captures local anomaly shapes (spike, step, frequency glitch) with translation invariance. The 64-sample quantized sinusoids are stationary except for the injected event, so a small receptive field suffices. Expected dev accuracy >0.988 at ~2000 instructions/item. If accuracy ≤0.988 the inductive bias adds no value over the linear baseline.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 60
KERNEL, OUT_CH = 3, 8
VAL_FRAC = 0.2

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
    assert d == 64
    rng = np.random.default_rng(SEED)

    # per-position z-score on train split
    split = int(n * (1 - VAL_FRAC))
    idx = rng.permutation(n)
    tr_idx, val_idx = idx[:split], idx[split:]
    mu = X[tr_idx].mean(0).astype(np.float32)
    sd = X[tr_idx].std(0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd

    # init weights
    Wc = rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL)).astype(np.float32)
    bc = np.zeros(OUT_CH, np.float32)
    Wl = rng.normal(0, math.sqrt(2.0 / OUT_CH), (OUT_CH, 2)).astype(np.float32)
    bl = np.zeros(2, np.float32)

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        conv = np.zeros((B, OUT_CH, 62), np.float32)
        for c in range(OUT_CH):
            for k in range(KERNEL):
                conv[:, c, :] += x[:, k:k+62] * Wc[c, k]
            conv[:, c, :] += bc[c]
        h = np.maximum(conv, 0)
        pool = h.max(axis=2)          # (B, OUT_CH)
        logits = pool @ Wl + bl       # (B, 2)
        return logits, pool, h

    def loss_grad(logits, y):
        # softmax + cross-entropy gradient
        lg = logits - logits.max(1, keepdims=True)
        exp = np.exp(lg)
        probs = exp / exp.sum(1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)

    best_val = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[tr_idx][idx], y[tr_idx][idx]
            logits, pool, h = forward(xb)
            g = loss_grad(logits, yb)                     # (B, 2)
            # linear grad
            dWl = pool.T @ g + L2 * Wl
            dbl = g.sum(0)
            # pool grad
            g_pool = g @ Wl.T                             # (B, OUT_CH)
            # max-pool mask
            mask = (h == h.max(axis=2, keepdims=True)).astype(np.float32)
            # ReLU mask
            mask *= (h > 0).astype(np.float32)
            g_conv = mask * g_pool[:, :, None]            # (B, OUT_CH, 62)
            # conv grad
            dWc = np.zeros_like(Wc)
            dbc = g_conv.sum(axis=(0, 2))
            for c in range(OUT_CH):
                for k in range(KERNEL):
                    dWc[c, k] = (g_conv[:, c, :] * xb[:, k:k+62]).sum() + L2 * Wc[c, k]
            # Adam update (simplified: SGD with momentum)
            for param, grad in [(Wc, dWc), (bc, dbc), (Wl, dWl), (bl, dbl)]:
                param -= LR * grad

        # validation accuracy
        val_logits, _, _ = forward(Xn[val_idx])
        val_pred = val_logits.argmax(1)
        val_acc = (val_pred == y[val_idx]).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = (Wc.copy(), bc.copy(), Wl.copy(), bl.copy())

    # retrain on all data with best init
    Wc, bc, Wl, bl = best_params
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pool, h = forward(xb)
            g = loss_grad(logits, yb)
            dWl = pool.T @ g + L2 * Wl
            dbl = g.sum(0)
            g_pool = g @ Wl.T
            mask = (h == h.max(axis=2, keepdims=True)).astype(np.float32)
            mask *= (h > 0).astype(np.float32)
            g_conv = mask * g_pool[:, :, None]
            dWc = np.zeros_like(Wc)
            dbc = g_conv.sum(axis=(0, 2))
            for c in range(OUT_CH):
                for k in range(KERNEL):
                    dWc[c, k] = (g_conv[:, c, :] * xb[:, k:k+62]).sum() + L2 * Wc[c, k]
            for param, grad in [(Wc, dWc), (bc, dbc), (Wl, dWl), (bl, dbl)]:
                param -= LR * grad

    # export weights
    # magic 0x434E4E31 ('CNN1'), d, kernel, out_ch, classes
    head = struct.pack("<5i", 0x434E4E31, d, KERNEL, OUT_CH, 2)
    body = (Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wl.astype("<f4").tobytes() +
            bl.astype("<f4").tobytes() +
            mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(head + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], OC = hd[3], C = hd[4];
    if (d != 64 || K != 3 || OC != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expect = 20 + 4L*(OC*K + OC + OC*C + C + d + d);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Wc = p; p += OC*K;
    const float *bc = p; p += OC;
    const float *Wl = p; p += OC*C;
    const float *bl = p; p += C;
    const float *mu = p; p += d;
    const float *sd = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv[8][62], pool[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        for (int c = 0; c < OC; c++) {
            for (int t = 0; t < 62; t++) {
                float acc = bc[c];
                acc += xn[t]   * Wc[c*K + 0];
                acc += xn[t+1] * Wc[c*K + 1];
                acc += xn[t+2] * Wc[c*K + 2];
                conv[c][t] = acc > 0 ? acc : 0;
            }
            float mx = conv[c][0];
            for (int t = 1; t < 62; t++) if (conv[c][t] > mx) mx = conv[c][t];
            pool[c] = mx;
        }
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int u = 0; u < OC; u++) acc += pool[u] * Wl[u*C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```