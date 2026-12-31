```hypothesis
Family: label-cnn1d. A 1D CNN with weight sharing captures local temporal patterns (spikes, level shifts, frequency changes) better than per-position linear models. Fixed normalization avoids 64*256 lookup tables, reducing weights to ~100 params. Expect higher dev accuracy than label-linear at similar CPU cost; failure if accuracy not improved or inference >2x slower.
```
```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (chosen on tuning split: last 20% of train.in)
F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10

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
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # fixed normalization to [-1, 1]
    Xf = (X.astype(np.float32) - 128.0) / 128.0   # [n, d]

    # split: first 80% train, last 20% tuning (by file order)
    split = int(0.8 * n)
    Xtr, Xval = Xf[:split], Xf[split:]
    ytr, yval = y[:split], y[split:]
    ntr = Xtr.shape[0]

    rng = np.random.default_rng(SEED)
    # conv weights [F, K], bias [F]
    Wc = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # linear weights [F, C], bias [C]
    Wl = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    # Adam state
    mt = [np.zeros_like(p) for p in params]
    vt = [np.zeros_like(p) for p in params]
    t = 0

    def forward(x):
        # x: [B, d]
        B = x.shape[0]
        # valid convolution -> [B, F, d-K+1]
        out_len = d - K + 1
        conv_out = np.zeros((B, F, out_len), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += x[:, k:k+out_len] * Wc[f, k]
            conv_out[:, f, :] += bc[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pooling -> [B, F]
        pooled = conv_out.mean(axis=2)
        # linear
        logits = pooled @ Wl + bl
        return logits, pooled

    def loss_grad(logits, yb):
        B = logits.shape[0]
        maxl = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - maxl)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(ntr)
        for s in range(0, ntr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            logits, pooled = forward(xb)
            g = loss_grad(logits, yb)                    # [B, C]
            # grads for linear
            gWl = pooled.T @ g + L2 * Wl
            gbl = g.sum(axis=0)
            # backprop through pooling (average)
            g_pool = g @ Wl.T                            # [B, F]
            g_pool /= (d - K + 1)                        # average pooling gradient
            # backprop through ReLU
            # need conv_out before ReLU; recompute or store. Recompute for simplicity.
            B = xb.shape[0]
            out_len = d - K + 1
            conv_out = np.zeros((B, F, out_len), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += xb[:, k:k+out_len] * Wc[f, k]
                conv_out[:, f, :] += bc[f]
            g_conv = g_pool[:, :, None] * (conv_out > 0) # [B, F, out_len]
            # grads for conv
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            for f in range(F):
                gbc[f] = g_conv[:, f, :].sum()
                for k in range(K):
                    gWc[f, k] = (g_conv[:, f, :] * xb[:, k:k+out_len]).sum()
            gWc += L2 * Wc

            grads = [gWc, gbc, gWl, gbl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mt[i] = 0.9 * mt[i] + 0.1 * gr
                vt[i] = 0.999 * vt[i] + 0.001 * gr * gr
                m_hat = mt[i] / (1 - 0.9 ** t)
                v_hat = vt[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        logits_val, _ = forward(Xval)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == yval).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on full data with best epoch count (approximate by running same epochs again)
    # simpler: just use best_params and write them.
    Wc, bc, Wl, bl = best_params

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int out_len = d - K + 1;
    long expected = 20L + 4L*(F*K + F + F*C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Wc = (const float *)(hd + 5);
    const float *bc = Wc + F*K;
    const float *Wl = bc + F;
    const float *bl = Wl + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * out_len);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 128.0f) / 128.0f;

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                float val = bc[f];
                for (int kk = 0; kk < K; kk++) val += xf[t+kk] * Wc[f*K + kk];
                if (val < 0) val = 0;
                conv_out[f*out_len + t] = val;
                sum += val;
            }
            pooled[f] = sum / out_len;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float val = bl[c];
            for (int f = 0; f < F; f++) val += pooled[f] * Wl[f*C + c];
            logits[c] = val;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```