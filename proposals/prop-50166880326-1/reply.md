```hypothesis
Family: label-conv1d. A tiny 1D CNN (kernel=3, 16 filters, ReLU, global max-pool, linear) learns local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses. With only ~230 learned parameters it stays extremely fast and small. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1->16, k=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(16->2).
Exported weights: magic, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
F = 16          # number of filters
K = 3           # kernel size
PAD = 1         # padding to keep length
MAGIC = 0x434E5631  # '1VNC'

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
    assert d == 64 and C == 2, "expected 64 bytes, 2 classes"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization (fixed, not learned)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mean) / std)  # (n, d)

    rng = np.random.default_rng(SEED)

    # He init for conv (ReLU), Xavier for fc
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / (F + C)), size=(F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    shapes = [p.shape for p in params]
    state_m = [np.zeros_like(p) for p in params]
    state_v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(xb):  # xb: (B, d) normalized
        B = xb.shape[0]
        # conv1d with padding=1, stride=1
        conv_out = np.zeros((B, F, d), np.float32)
        for f in range(F):
            wf = W_conv[f]
            bf = b_conv[f]
            # vectorized over batch and time
            # padding: index -1 and d are zero
            # t=0: xb[:,0]*wf[1] + xb[:,1]*wf[2] + bf
            # t=1..d-2: xb[:,t-1]*wf[0] + xb[:,t]*wf[1] + xb[:,t+1]*wf[2] + bf
            # t=d-1: xb[:,d-2]*wf[0] + xb[:,d-1]*wf[1] + bf
            conv_out[:, f, 0] = xb[:, 0] * wf[1] + xb[:, 1] * wf[2] + bf
            for t_idx in range(1, d - 1):
                conv_out[:, f, t_idx] = (xb[:, t_idx - 1] * wf[0] +
                                         xb[:, t_idx] * wf[1] +
                                         xb[:, t_idx + 1] * wf[2] + bf)
            conv_out[:, f, d - 1] = xb[:, d - 2] * wf[0] + xb[:, d - 1] * wf[1] + bf
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=2)  # (B, F)
        logits = pool_out @ W_fc + b_fc  # (B, C)
        return logits, pool_out, relu_out, conv_out

    def loss_and_grad(xb, yb):
        B = xb.shape[0]
        logits, pool_out, relu_out, conv_out = forward_batch(xb)
        # softmax + cross-entropy
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

        # grad logits
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # fc grads
        dW_fc = pool_out.T @ dlogits
        db_fc = dlogits.sum(axis=0)

        # pool grad (max pool)
        dpool = dlogits @ W_fc.T  # (B, F)
        # relay through max pool: only the max position gets gradient
        drelu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(F):
                max_pos = np.argmax(relu_out[b, f])
                drelu[b, f, max_pos] = dpool[b, f]

        # ReLU grad
        dconv = drelu * (conv_out > 0)

        # conv grads
        dW_conv = np.zeros_like(W_conv)
        db_conv = np.zeros_like(b_conv)
        # For each filter, each kernel weight
        # dW_conv[f, k] = sum_{b, t} dconv[b, f, t] * input_at(t, k)
        # input_at(t, 0) = xb[:, t-1] (0 if t==0)
        # input_at(t, 1) = xb[:, t]
        # input_at(t, 2) = xb[:, t+1] (0 if t==d-1)
        for f in range(F):
            db_conv[f] = dconv[:, f].sum()
            # k=0 (left)
            dW_conv[f, 0] = (dconv[:, f, 1:] * xb[:, :-1]).sum()
            # k=1 (center)
            dW_conv[f, 1] = (dconv[:, f] * xb).sum()
            # k=2 (right)
            dW_conv[f, 2] = (dconv[:, f, :-1] * xb[:, 1:]).sum()

        grads = [dW_conv, db_conv, dW_fc, db_fc]
        return loss, grads

    # training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            loss, grads = loss_and_grad(xb, yb)
            epoch_loss += loss * len(idx)
            batches += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state_m[i], state_v[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
        # optional: print progress
        # print(f"epoch {epoch+1}: loss {epoch_loss/n:.6f}", file=sys.stderr)

    # write weights.bin
    # layout: magic, d, F, K, C (int32)
    # then float32 arrays: mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0 or 1) per record. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pool_out = malloc(sizeof(float) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            float *out_f = conv_out + f * d;
            // t=0
            out_f[0] = norm[0] * wf[1] + norm[1] * wf[2] + bf;
            // t=1..d-2
            for (int t = 1; t < d - 1; t++) {
                out_f[t] = norm[t - 1] * wf[0] + norm[t] * wf[1] + norm[t + 1] * wf[2] + bf;
            }
            // t=d-1
            out_f[d - 1] = norm[d - 2] * wf[0] + norm[d - 1] * wf[1] + bf;
            // ReLU in-place
            for (int t = 0; t < d; t++) if (out_f[t] < 0) out_f[t] = 0;
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }
        // linear
        float scores[2] = {b_fc[0], b_fc[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pool_out[f] * W_fc[f * C + 0];
            scores[1] += pool_out[f] * W_fc[f * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```