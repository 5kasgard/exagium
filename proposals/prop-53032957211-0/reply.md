```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel=3, ReLU, global max-pool, linear) captures local temporal anomalies (spikes, shifts, frequency changes) that per-position logistic regression misses. The model has ~1500 multiply-adds per item, far cheaper than the best CNN tried (51793 insn). If dev accuracy is not above 0.9880 at ~2000 insn, the family does not improve the frontier.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 2027
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 60
KERNEL, FILTERS = 3, 8
PAD = KERNEL // 2  # 1 -> output length 64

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
    assert d == 64 and C == 2 and KERNEL == 3 and FILTERS == 8

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, 64, 1)

    # params
    Wc = (rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (FILTERS, 1, KERNEL)).astype(np.float32))
    bc = np.zeros(FILTERS, np.float32)
    Wl = (rng.normal(0, math.sqrt(2.0 / FILTERS), (C, FILTERS)).astype(np.float32))
    bl = np.zeros(C, np.float32)

    # Adam state
    params = [Wc, bc, Wl, bl]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):  # x: (B, 64, 1)
        B = x.shape[0]
        # conv1d with padding=1
        xp = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
        out = np.zeros((B, 64, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                out[:, :, f] += xp[:, k:k+64, 0] * Wc[f, 0, k]
            out[:, :, f] += bc[f]
        np.maximum(out, 0, out=out)  # ReLU
        # global max pool
        pooled = out.max(axis=1)  # (B, FILTERS)
        # linear
        logits = pooled @ Wl.T + bl
        return logits, pooled, out

    def softmax_cross_entropy_grad(logits, y):
        # logits (B, C), y (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # grad linear
            gWl = g.T @ pooled + L2 * Wl
            gbl = g.sum(axis=0)

            # grad pool -> conv_out (max pool backprop)
            g_pool = g @ Wl  # (B, FILTERS)
            g_conv = np.zeros_like(conv_out)
            # max pool gradient: route to argmax positions
            argmax_pos = np.argmax(conv_out, axis=1)  # (B, FILTERS)
            for b in range(g_pool.shape[0]):
                for f in range(FILTERS):
                    g_conv[b, argmax_pos[b, f], f] = g_pool[b, f]

            # ReLU mask
            g_conv[conv_out == 0] = 0

            # grad conv
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            xp = np.pad(xb, ((0,0),(PAD,PAD),(0,0)), mode='constant')
            for f in range(FILTERS):
                for k in range(KERNEL):
                    gWc[f, 0, k] = (xp[:, k:k+64, 0] * g_conv[:, :, f]).sum() + L2 * Wc[f, 0, k]
                gbc[f] = g_conv[:, :, f].sum()

            grads = [gWc, gbc, gWl, gbl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # final forward on all training data to ensure weights are stable? Not needed.
    # Pack weights
    # header: magic, input_len, kernel, filters, classes
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        Wc.astype("<f4").tobytes() +
        bc.astype("<f4").tobytes() +
        Wl.astype("<f4").tobytes() +
        bl.astype("<f4").tobytes()
    )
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected arch\n"); return 3; }

    size_t expect = 20 + 4L*(d + d + F*K + F + C*F + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expect); return 3; }

    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += val * Wc[f * K + kk];
                }
                conv_out[j * F + f] = acc > 0 ? acc : 0.0f; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int j = 1; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * Wl[c * F + f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```