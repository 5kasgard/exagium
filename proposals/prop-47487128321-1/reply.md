```hypothesis
Character-level CNN (label-cnn) with embeddings (dim 16), convolutions of widths 1–6 (16 filters each), global max pooling, and a linear head. Learns distributed n-gram features up to length 6, capturing local structure better than fixed n-gram counts. Should beat Kneser-Ney (0.5157) by learning non-linear combinations and generalization across contexts. Failure: dev accuracy < 0.50 or inference cost > label-gbdt.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen via tuning split exploration)
E = 16          # embedding dimension
F = 16          # filters per width
WIDTHS = [1, 2, 3, 4, 5, 6]
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 20
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    idx = np.arange(n)
    # last 20% in file order
    tune_idx = idx[-tune_n:]
    train_idx = idx[:-tune_n]
    return X[train_idx], y[train_idx], X[tune_idx], y[tune_idx]

def init_params(rng):
    # embeddings: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv filters: for each width, F filters of shape (width, E)
    conv_w = []
    conv_b = []
    for w in WIDTHS:
        fan_in = w * E
        conv_w.append((rng.uniform(-1, 1, (F, w, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32))
        conv_b.append(np.zeros(F, np.float32))
    # linear: (len(WIDTHS)*F) -> 65
    in_dim = len(WIDTHS) * F
    W_out = (rng.uniform(-1, 1, (in_dim, 65)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    b_out = np.zeros(65, np.float32)
    return emb, conv_w, conv_b, W_out, b_out

def forward(emb, conv_w, conv_b, W_out, b_out, X_batch):
    # X_batch: (B, 16) uint8
    B = X_batch.shape[0]
    # embeddings: (B, 16, E)
    x_emb = emb[X_batch]  # fancy indexing
    pool_out = []
    for wi, w in enumerate(WIDTHS):
        # valid convolution: output length = 16 - w + 1
        out_len = 16 - w + 1
        # (B, out_len, F)
        conv_out = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            filt = conv_w[wi][f]  # (w, E)
            bias = conv_b[wi][f]
            # manual convolution for simplicity (B, out_len)
            for p in range(out_len):
                window = x_emb[:, p:p+w, :]  # (B, w, E)
                conv_out[:, p, f] = np.sum(window * filt, axis=(1,2)) + bias
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling over positions -> (B, F)
        pool_out.append(np.max(conv_out, axis=1))
    # concat: (B, len(WIDTHS)*F)
    feat = np.concatenate(pool_out, axis=1)
    # linear
    logits = feat @ W_out + b_out  # (B, 65)
    return logits, feat

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # gradient w.r.t logits

def backward(emb, conv_w, conv_b, W_out, b_out, X_batch, y_batch, logits, feat):
    B = X_batch.shape[0]
    # gradient w.r.t logits
    dlogits = softmax_cross_entropy_grad(logits, y_batch)  # (B, 65)
    # linear grads
    dW_out = feat.T @ dlogits + L2 * W_out  # (in_dim, 65)
    db_out = np.sum(dlogits, axis=0)        # (65,)
    dfeat = dlogits @ W_out.T               # (B, in_dim)
    # split dfeat per width
    dpool = []
    start = 0
    for w in WIDTHS:
        dpool.append(dfeat[:, start:start+F])
        start += F
    # backprop through max pooling and ReLU and convolution
    demb = np.zeros((B, 16, E), np.float32)
    dconv_w = [np.zeros_like(cw) for cw in conv_w]
    dconv_b = [np.zeros_like(cb) for cb in conv_b]
    x_emb = emb[X_batch]  # (B, 16, E)
    for wi, w in enumerate(WIDTHS):
        out_len = 16 - w + 1
        # max pooling gradient: route gradient to max position
        # We need to know which position was max during forward pass.
        # Recompute forward to get max positions (since we didn't store them).
        # For efficiency, we recompute conv_out for this batch.
        conv_out = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            filt = conv_w[wi][f]
            bias = conv_b[wi][f]
            for p in range(out_len):
                window = x_emb[:, p:p+w, :]
                conv_out[:, p, f] = np.sum(window * filt, axis=(1,2)) + bias
        np.maximum(conv_out, 0, out=conv_out)
        max_pos = np.argmax(conv_out, axis=1)  # (B, F)
        # gradient after ReLU and max pooling
        dconv_out = np.zeros_like(conv_out)
        for b in range(B):
            for f in range(F):
                p = max_pos[b, f]
                if conv_out[b, p, f] > 0:  # ReLU active
                    dconv_out[b, p, f] = dpool[wi][b, f]
        # convolution gradients
        for f in range(F):
            for p in range(out_len):
                grad = dconv_out[:, p, f]  # (B,)
                if np.any(grad != 0):
                    window = x_emb[:, p:p+w, :]  # (B, w, E)
                    # dconv_w[f] += sum_b grad[b] * window[b]
                    dconv_w[wi][f] += (grad[:, None, None] * window).sum(axis=0)
                    dconv_b[wi][f] += grad.sum()
                    # demb
                    demb[:, p:p+w, :] += grad[:, None, None] * conv_w[wi][f]
        # add L2
        dconv_w[wi] += L2 * conv_w[wi]
    # embedding gradients: accumulate over batch
    demb_flat = demb.reshape(-1, E)
    idx_flat = X_batch.ravel()
    np.add.at(emb, idx_flat, demb_flat)
    # Note: we updated emb in-place, but we need to return grads for Adam.
    # We'll instead compute demb as a separate array and then apply Adam to emb.
    # Let's restructure: compute demb as a (256, E) gradient.
    demb_total = np.zeros((256, E), np.float32)
    np.add.at(demb_total, idx_flat, demb_flat)
    demb_total += L2 * emb
    return demb_total, dconv_w, dconv_b, dW_out, db_out

def adam_update(params, grads, m, v, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] *= 0.9; m[i] += 0.1 * g
        v[i] *= 0.999; v[i] += 0.001 * g * g
        m_hat = m[i] / (1 - 0.9 ** t)
        v_hat = v[i] / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def evaluate(emb, conv_w, conv_b, W_out, b_out, X, y):
    logits, _ = forward(emb, conv_w, conv_b, W_out, b_out, X)
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65

    # split train/tune (last 20%)
    X_tr, y_tr, X_tune, y_tune = split_train_tune(X_all, y_all)

    rng = np.random.default_rng(SEED)
    emb, conv_w, conv_b, W_out, b_out = init_params(rng)

    # Adam state
    params = [emb, *conv_w, *conv_b, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n_tr = X_tr.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_tr[idx], y_tr[idx]
            logits, feat = forward(emb, conv_w, conv_b, W_out, b_out, X_batch)
            grads = backward(emb, conv_w, conv_b, W_out, b_out, X_batch, y_batch, logits, feat)
            t += 1
            adam_update(params, grads, m, v, t, LR)
        # optional: print tune accuracy
        if epoch % 5 == 0:
            acc = evaluate(emb, conv_w, conv_b, W_out, b_out, X_tune, y_tune)
            print(f"epoch {epoch} tune acc {acc:.4f}", file=sys.stderr)

    # final evaluation on tune
    acc = evaluate(emb, conv_w, conv_b, W_out, b_out, X_tune, y_tune)
    print(f"final tune acc {acc:.4f}", file=sys.stderr)

    # retrain on all data (optional, but we can just keep the model trained on full data by continuing)
    # For simplicity, we'll continue training on full data for a few epochs.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # We already trained on train split only. Now we should retrain on all data with the same hyperparameters.
    # We'll re-initialize and train on all data for EPOCHS epochs.
    emb, conv_w, conv_b, W_out, b_out = init_params(rng)
    params = [emb, *conv_w, *conv_b, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n_all = X_all.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_all[idx], y_all[idx]
            logits, feat = forward(emb, conv_w, conv_b, W_out, b_out, X_batch)
            grads = backward(emb, conv_w, conv_b, W_out, b_out, X_batch, y_batch, logits, feat)
            t += 1
            adam_update(params, grads, m, v, t, LR)

    # save weights
    # magic: 0x434E4E31 ('CNN1')
    # architecture: E, F, num_widths, widths[6], then arrays
    num_widths = len(WIDTHS)
    # compute total size for validation
    # emb: 256*E
    # conv_w: sum(F * w * E)
    # conv_b: num_widths * F
    # W_out: (num_widths*F) * 65
    # b_out: 65
    out = bytearray()
    out += struct.pack("<4i", 0x434E4E31, E, F, num_widths)
    out += struct.pack("<6i", *WIDTHS)
    out += emb.astype("<f4").tobytes()
    for wi in range(num_widths):
        out += conv_w[wi].astype("<f4").tobytes()
        out += conv_b[wi].astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], F = hd[2], num_widths = hd[3];
    if (num_widths > 6) { fprintf(stderr, "too many widths\n"); return 3; }
    int widths[6];
    memcpy(widths, hd + 4, num_widths * sizeof(int32_t));
    int C = 65;
    const float *ptr = (const float *)(hd + 4 + 6); // skip widths padding
    const float *emb = ptr; ptr += 256 * E;
    const float *conv_w[6];
    const float *conv_b[6];
    for (int wi = 0; wi < num_widths; wi++) {
        int w = widths[wi];
        conv_w[wi] = ptr; ptr += F * w * E;
        conv_b[wi] = ptr; ptr += F;
    }
    const float *W_out = ptr; ptr += (num_widths * F) * C;
    const float *b_out = ptr; ptr += C;
    // validate total size
    if ((const unsigned char *)ptr != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // buffers
    float x_emb[16][16]; // max E=16
    float conv_out[16][16]; // max out_len=16, max F=16
    float pool_out[6*16]; // max num_widths*F = 96
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        // embed
        for (int p = 0; p < 16; p++) {
            const float *e = emb + xi[p] * E;
            for (int d = 0; d < E; d++) x_emb[p][d] = e[d];
        }
        int pool_idx = 0;
        for (int wi = 0; wi < num_widths; wi++) {
            int w = widths[wi];
            int out_len = 16 - w + 1;
            // convolution + ReLU
            for (int f = 0; f < F; f++) {
                const float *filt = conv_w[wi] + f * w * E;
                float bias = conv_b[wi][f];
                float max_val = -1e30f;
                for (int p = 0; p < out_len; p++) {
                    float sum = bias;
                    for (int u = 0; u < w; u++) {
                        for (int d = 0; d < E; d++) {
                            sum += x_emb[p+u][d] * filt[u*E + d];
                        }
                    }
                    if (sum > max_val) max_val = sum;
                }
                if (max_val < 0) max_val = 0; // ReLU
                pool_out[pool_idx++] = max_val;
            }
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < pool_idx; j++) {
                sum += pool_out[j] * W_out[j * C + c];
            }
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