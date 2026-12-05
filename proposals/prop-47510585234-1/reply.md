```hypothesis
A shallow 1D convolutional network with byte embeddings captures local n-gram statistics
more flexibly than fixed-order Kneser-Ney, while remaining tiny and fast.  On this
16-byte context task it should exceed 0.52 dev accuracy with <10k Ir/item.
Failure: accuracy ≤ 0.515 or Ir/item ≥ 15000.
```
```python
"""CNN family: 16-byte context -> byte embeddings -> 1D conv (kernel=3, 64 ch) ->
ReLU -> global max pool -> linear -> 65 classes.  Trained with Adam on full train
after choosing epochs on last 20% tuning split.  Weights: magic 0x434E4E31."""
import json, math, struct, sys
import numpy as np

SEED = 1
EMB_DIM = 16
NUM_FILTERS = 64
KERNEL = 3
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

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
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # params
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, EMB_DIM, KERNEL)) * math.sqrt(6.0 / (EMB_DIM * KERNEL))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, NUM_FILTERS)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # embedding
        x = emb[Xb]                     # (B, d, E)
        # conv1d valid
        out_len = d - KERNEL + 1        # 14
        conv_out = np.zeros((B, out_len, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += x[:, k:k+out_len, :] @ conv_w[f, :, k].T
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool
        pooled = conv_out.max(axis=1)   # (B, NUM_FILTERS)
        # linear
        logits = pooled @ fc_w.T + fc_b
        return logits, pooled, conv_out, x

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        loss = -np.log(np.maximum(probs[np.arange(B), yb] + 1.0, 1e-12)).mean()
        return loss, probs.astype(np.float32)

    def accuracy(Xd, yd):
        corr = 0
        for s in range(0, len(Xd), BATCH):
            xb, yb = Xd[s:s+BATCH], yd[s:s+BATCH]
            logits, _, _, _ = forward(xb)
            corr += (logits.argmax(1) == yb).sum()
        return corr / len(Xd)

    # Phase 1: train on 80%, validate on 20% to pick best epoch
    best_acc, best_epoch, best_params = -1, 0, None
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out, x = forward(xb)
            loss, grad_logits = loss_grad(logits, yb)

            # backward
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)

            grad_pooled = grad_logits @ fc_w
            # max pool backward
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(grad_pooled.shape[0]):
                for f in range(NUM_FILTERS):
                    pos = conv_out[b, :, f].argmax()
                    grad_conv_out[b, pos, f] = grad_pooled[b, f]
            # ReLU backward
            grad_conv_out[conv_out <= 0] = 0

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, :, k] = x[:, k:k+out_len, :].transpose(0,2,1) @ grad_conv_out[:, :, f]

            grad_emb = np.zeros_like(emb)
            for b in range(xb.shape[0]):
                for k in range(KERNEL):
                    for f in range(NUM_FILTERS):
                        grad_emb[xb[b, k:k+out_len], :] += grad_conv_out[b, :, f][:, None] * conv_w[f, :, k]

            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_acc = accuracy(X_va, y_va)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch > 10:   # early stop
            break

    # Phase 2: retrain on full data for best_epoch
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, x = forward(xb)
            loss, grad_logits = loss_grad(logits, yb)

            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)

            grad_pooled = grad_logits @ fc_w
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(grad_pooled.shape[0]):
                for f in range(NUM_FILTERS):
                    pos = conv_out[b, :, f].argmax()
                    grad_conv_out[b, pos, f] = grad_pooled[b, f]
            grad_conv_out[conv_out <= 0] = 0

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, :, k] = x[:, k:k+out_len, :].transpose(0,2,1) @ grad_conv_out[:, :, f]

            grad_emb = np.zeros_like(emb)
            for b in range(xb.shape[0]):
                for k in range(KERNEL):
                    for f in range(NUM_FILTERS):
                        grad_emb[xb[b, k:k+out_len], :] += grad_conv_out[b, :, f][:, None] * conv_w[f, :, k]
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb, conv_w, conv_b, fc_w, fc_b = params

    # write weights
    # magic, d, E, num_filters, kernel, C
    header = struct.pack("<6i", 0x434E4E31, d, EMB_DIM, NUM_FILTERS, KERNEL, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* CNN inference: ./infer weights.bin in.rec N
 * Input record = 16 bytes. Output record = 1 byte (class index). */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * E * K
        + 4L * F
        + 4L * C * F
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // conv1d valid
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *bias = conv_b + f;
            float *out = conv_out + f;
            for (int t = 0; t < out_len; t++) {
                float sum = *bias;
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)f * E + 0) * K + kk;
                    const float *in = x_emb + (t + kk) * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e * K];
                }
                out[t * F] = sum;
            }
        }

        // ReLU + global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv > 0 ? maxv : 0;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[(long)c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```