```hypothesis
Family: label-tinycnn (1D CNN with 8 filters, kernel=3, ReLU, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss.
A tiny shared-kernel CNN detects these patterns translation-invariantly with ~1500 MACs/item.
Failure: If dev accuracy ≤ label-linear (≈0.95) or instructions/item > 2× label-linear.
```
```python
"""label-tinycnn: 1D CNN (8 filters, kernel=3, ReLU, global max-pool, linear) for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed=1, numpy only)"""
import json, math, struct, sys

import numpy as np

# hyper-parameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 8
KERNEL = 3          # odd, so padding=1 gives same length
PADDING = KERNEL // 2
CLASSES = 2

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
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X.astype(np.float32) - mu) / sd)      # (n, 64)

    # parameters
    # conv: (N_FILTERS, KERNEL)
    Wc = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(N_FILTERS, np.float32)
    # linear: (CLASSES, N_FILTERS)
    Wl = (rng.uniform(-1, 1, (CLASSES, N_FILTERS)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    bl = np.zeros(CLASSES, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # pad
        xp = np.pad(xb, ((0,0), (PADDING, PADDING)), mode='constant')  # (B, 66)
        # conv: for each filter, slide kernel
        # vectorized: (B, 64, KERNEL) * (N_FILTERS, KERNEL) -> (B, 64, N_FILTERS)
        # but we can do: for each filter, compute conv1d
        # simpler: im2col
        col = np.lib.stride_tricks.sliding_window_view(xp, KERNEL, axis=1)  # (B, 64, 3)
        # col: (B, 64, 3)
        # Wc: (8, 3)
        # conv = col @ Wc.T + bc  -> (B, 64, 8)
        conv = np.einsum('bjk,fk->bfj', col, Wc) + bc  # (B, 8, 64) after transpose? let's do (B, 64, 8)
        # actually einsum: bjk, fk -> bfj  gives (B, N_FILTERS, 64)
        # ReLU
        act = np.maximum(conv, 0)
        # global max pool over time (axis=2)
        pooled = act.max(axis=2)  # (B, N_FILTERS)
        # linear
        logits = pooled @ Wl.T + bl  # (B, 2)
        return logits, pooled, act, col

    def softmax_cross_entropy_grad(logits, yb):
        # logits (B, 2), yb (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = probs.copy()
        grad[np.arange(B), yb] -= 1.0
        grad /= B
        return grad, probs  # grad w.r.t logits

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xz[idx]
            yb = y[idx]
            B = len(yb)

            # forward
            logits, pooled, act, col = forward(xb)

            # loss grad
            glogits, _ = softmax_cross_entropy_grad(logits, yb)  # (B, 2)

            # linear grad
            gWl = glogits.T @ pooled + L2 * Wl   # (2, 8)
            gbl = glogits.sum(axis=0)            # (2,)
            gpooled = glogits @ Wl               # (B, 8)

            # max-pool grad: route to max positions
            gact = np.zeros_like(act)            # (B, 8, 64)
            max_pos = act.argmax(axis=2)         # (B, 8)
            for b in range(B):
                for f in range(N_FILTERS):
                    gact[b, f, max_pos[b, f]] = gpooled[b, f]

            # ReLU grad
            gconv = gact * (act > 0)             # (B, 8, 64)

            # conv grad w.r.t Wc, bc
            # gconv: (B, 8, 64), col: (B, 64, 3)
            # gWc[f, k] = sum_b sum_t gconv[b, f, t] * col[b, t, k]
            gWc = np.einsum('bfk,btk->fk', gconv, col) + L2 * Wc  # (8, 3)
            gbc = gconv.sum(axis=(0, 2))         # (8,)

            grads = [gWc, gbc, gWl, gbl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    # magic, d, N_FILTERS, KERNEL, CLASSES
    # then mu[64], sd[64], Wc[8,3], bc[8], Wl[2,8], bl[2] all float32 little-endian
    magic = 0x54434E31  # 'T C N 1' little-endian
    hdr = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, CLASSES)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        Wc.astype("<f4").tobytes() +
        bc.astype("<f4").tobytes() +
        Wl.astype("<f4").tobytes() +
        bl.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel=3, pad=1, ReLU, global max-pool, linear 8->2.
 * Input: 64 bytes per record. Output: 1 byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)C * F * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mu = ptr; ptr += d;
    const float *sd = ptr; ptr += d;
    const float *Wc = ptr; ptr += (size_t)F * K;
    const float *bc = ptr; ptr += F;
    const float *Wl = ptr; ptr += (size_t)C * F;
    const float *bl = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xz[64];
    float conv_out[8][64];   // [filter][time]
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            const float *w = Wc + (size_t)f * K;
            float b = bc[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xz[idx] * w[kk];
                }
                conv_out[f][t] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // global max pool per filter
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f][0];
            for (int t = 1; t < d; t++) if (conv_out[f][t] > mx) mx = conv_out[f][t];
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wl[(size_t)c * F + f];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```