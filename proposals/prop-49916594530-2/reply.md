```hypothesis
Family: label-conv1d (tiny 1D CNN with global average pooling).
Why: Anomalies (spike, level shift, freq change) are local temporal patterns; a width-5 convolution over 64 z-scored positions captures them with 8 filters, then global pooling gives shift-invariant 8-dim summary. Linear head classifies. Only ~200 params + 128 norm stats.
Failure signal: Dev accuracy ≤ label-linear + 0.5% or inference cycles > 2× label-linear.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(1->8, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(8->C).
Deterministic (seed 1), Adam lr=1e-3, L2=1e-4, batch=64, epochs=50 with early stop on last 20% tuning split."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
FILTERS, KERNEL = 8, 5
PAD = KERNEL // 2
MAGIC = 0x434E5631  # 'CNV1' little-endian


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
    d = X.shape[1]
    n = X.shape[0]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    # per-position z-score on full train (for final model), but compute on train_split for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, va_idx = idx[:split], idx[split:]

    # compute norm stats on training split only
    mu = X[tr_idx].mean(axis=0).astype(np.float32)
    sd = X[tr_idx].std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # init weights
    rng = np.random.default_rng(SEED)
    Wc = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (FILTERS, 1, KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    Wf = rng.normal(0, math.sqrt(2.0 / FILTERS), (C, FILTERS)).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv: (B, d, 1) * (F, 1, K) -> (B, d, F)
        # manual conv for simplicity (d=64 small)
        h = np.zeros((B, d, FILTERS), np.float32)
        for f in range(FILTERS):
            w = Wc[f, 0]
            for k in range(KERNEL):
                pos = k - PAD
                if 0 <= pos < d:
                    h[:, :, f] += x[:, pos:pos+1] * w[k]  # broadcast
        h += bc
        h = np.maximum(h, 0)  # ReLU
        # global avg pool
        p = h.mean(axis=1)  # (B, F)
        # linear
        logits = p @ Wf.T + bf  # (B, C)
        return logits, h, p

    def loss_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        grad_logits = probs / B
        loss = -np.log(np.clip(probs[np.arange(B), y] + 1, 1e-12, 1)).mean()  # approx
        return grad_logits, loss

    best_va_acc, best_epoch, best_params = 0, 0, None
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            bidx = tr_idx[order[s:s+BATCH]]
            xb, yb = Xn[bidx], y[bidx]
            logits, _, _ = forward(xb)
            g_logits, _ = loss_grad(logits, yb)
            # backprop
            # grad fc
            p = np.maximum(xb @ np.zeros((d, FILTERS)) + 0, 0)  # dummy, recompute
            # recompute forward with storage
            logits, h, p = forward(xb)
            g_logits, _ = loss_grad(logits, yb)
            g_Wf = g_logits.T @ p + L2 * Wf
            g_bf = g_logits.sum(axis=0)
            g_p = g_logits @ Wf  # (B, F)
            # grad pool
            g_h = g_p[:, None, :] / d  # (B, 1, F)
            # grad ReLU
            g_h *= (h > 0)
            # grad conv
            g_Wc = np.zeros_like(Wc)
            g_bc = np.zeros_like(bc)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    pos = k - PAD
                    if 0 <= pos < d:
                        g_Wc[f, 0, k] = (g_h[:, pos, f] * xb[:, pos]).sum()
                g_bc[f] = g_h[:, :, f].sum()
            g_Wc += L2 * Wc

            grads = [g_Wc, g_bc, g_Wf, g_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        va_logits, _, _ = forward(Xn[va_idx])
        va_pred = va_logits.argmax(axis=1)
        va_acc = (va_pred == y[va_idx]).mean()
        if va_acc > best_va_acc:
            best_va_acc, best_epoch = va_acc, epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= 5:
            break

    # retrain on all data for best_epoch+1 epochs
    Wc, bc, Wf, bf = best_params
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            bidx = order[s:s+BATCH]
            xb, yb = Xn[bidx], y[bidx]
            logits, h, p = forward(xb)
            g_logits, _ = loss_grad(logits, yb)
            g_Wf = g_logits.T @ p + L2 * Wf
            g_bf = g_logits.sum(axis=0)
            g_p = g_logits @ Wf
            g_h = g_p[:, None, :] / d
            g_h *= (h > 0)
            g_Wc = np.zeros_like(Wc)
            g_bc = np.zeros_like(bc)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    pos = k - PAD
                    if 0 <= pos < d:
                        g_Wc[f, 0, k] = (g_h[:, pos, f] * xb[:, pos]).sum()
                g_bc[f] = g_h[:, :, f].sum()
            g_Wc += L2 * Wc
            grads = [g_Wc, g_bc, g_Wf, g_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    Wc, bc, Wf, bf = params
    # flatten conv weights: (F, K)
    Wc_flat = Wc.reshape(FILTERS, KERNEL)
    # verify sizes
    expected = 16 + 4 * (d * 2 + FILTERS * KERNEL + FILTERS + C * FILTERS + C)
    out = struct.pack("<5i", MAGIC, d, FILTERS, KERNEL, C)
    out += mu.tobytes() + sd.tobytes()
    out += Wc_flat.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    assert len(out) == expected, f"{len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (d * 2 + F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;                 // [F][K]
    const float *bc = Wc + F * K;             // [F]
    const float *Wf = bc + F;                 // [C][F]
    const float *bf = Wf + C * F;             // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], h[64][8], p[8], logits[2];
    const int PAD = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos = j + kk - PAD;
                    if (pos >= 0 && pos < d) acc += xn[pos] * Wc[f * K + kk];
                }
                h[j][f] = acc > 0 ? acc : 0;
            }
        }
        // global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += h[j][f];
            p[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = bf[c];
            for (int f = 0; f < F; f++) acc += p[f] * Wf[c * F + f];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```