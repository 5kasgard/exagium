```hypothesis
A tiny 1D CNN (16 filters, kernel 5, global average pooling, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) better than a per-sample linear model. With only ~1k parameters it adds ~5k multiply-adds per window, far below the linear model's cost, so it should win on accuracy at similar or lower CPU. If dev accuracy does not exceed label-linear by ≥1%, the extra complexity is not justified.
```
```python
"""label-cnn1d: 1D convolution + global average pooling + linear head for 64-byte windows.
train.py: deterministic, numpy only, single thread. Exports weights for infer.c."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then retrained on all train)
N_FILTERS = 16
KERNEL = 5
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
SEED = 1

def read_recs(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(read_recs(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_recs(sys.argv[3])], np.int64)
    n = X.shape[0]

    # Per-position z-score on full train (as card says: tune on last 20%, then train on all)
    mu = X.mean(0).astype(np.float32)
    sd = X.std(0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd

    rng = np.random.default_rng(SEED)
    # He init for conv, Xavier for linear
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (N_FILTERS, KERNEL)).astype(np.float32))
    conv_b = np.zeros(N_FILTERS, np.float32)
    lin_w  = (rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32))
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):   # x: (B, d)
        # conv1d with padding=2 (same length)
        B = x.shape[0]
        pad = KERNEL // 2
        xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
        h = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                h[:,:,f] += xp[:,k:k+d] * conv_w[f,k]
            h[:,:,f] += conv_b[f]
        h = np.maximum(h, 0)                 # ReLU
        h = h.mean(axis=1)                   # global average pool -> (B, N_FILTERS)
        logits = h @ lin_w + lin_b           # (B, C)
        return logits, h

    def backward(x, h, grad_logits):        # grad_logits: (B, C)
        B = x.shape[0]
        # linear grads
        grad_lin_w = h.T @ grad_logits
        grad_lin_b = grad_logits.sum(0)
        grad_h = grad_logits @ lin_w.T       # (B, N_FILTERS)

        # ReLU grad
        grad_h = grad_h[:, None, :] * (h[:, None, :] > 0)  # (B, 1, N_FILTERS) * (B, d, N_FILTERS) -> (B, d, N_FILTERS)
        # Actually h after pool is (B, N_FILTERS), but we need pre-pool h (B, d, N_FILTERS)
        # We'll recompute pre-pool h in forward and return it; for simplicity, redo conv here.
        pad = KERNEL // 2
        xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
        pre_pool = np.zeros((B, d, N_FILTERS), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL):
                pre_pool[:,:,f] += xp[:,k:k+d] * conv_w[f,k]
            pre_pool[:,:,f] += conv_b[f]
        relu_mask = (pre_pool > 0).astype(np.float32)
        grad_pre = grad_h * relu_mask        # (B, d, N_FILTERS)

        # conv grads
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(N_FILTERS):
            grad_conv_b[f] = grad_pre[:,:,f].sum()
            for k in range(KERNEL):
                grad_conv_w[f,k] = (grad_pre[:,:,f] * xp[:,k:k+d]).sum()

        # L2
        grad_conv_w += L2 * conv_w
        grad_lin_w  += L2 * lin_w

        return [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    # Training loop
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            # softmax + cross-entropy grad
            logits -= logits.max(1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads = backward(xb, h, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5I", magic, d, N_FILTERS, KERNEL, C)
    blob = header
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += lin_w.astype("<f4").tobytes()
    blob += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer.c: 1D CNN with global average pooling.
 * ./infer weights.bin in.rec N  -> writes N records (1 byte each) to stdout. */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu   = (const float*)(wb + 20);
    const float *sd   = mu + d;
    const float *cw   = sd + d;                 // [F][K]
    const float *cb   = cw + (size_t)F*K;
    const float *lw   = cb + F;                 // [F][C]
    const float *lb   = lw + (size_t)F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h  = malloc(d * F * sizeof(float));   // pre-pool activations
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K/2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = cw + f*K;
            float b = cb[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float v = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += v * w[kk];
                }
                h[t*F + f] = acc > 0 ? acc : 0;
            }
        }
        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += h[t*F + f];
            pool[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = lb[c];
            for (int f = 0; f < F; f++) acc += pool[f] * lw[f*C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```