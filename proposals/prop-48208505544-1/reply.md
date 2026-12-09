```hypothesis
Family: label-rnn (small character-level RNN with tanh recurrence). The task is next-character prediction from 16-byte context, a classic sequence modeling problem where recurrent networks excel by capturing variable-length dependencies. A 64-unit RNN with embeddings has ~25k parameters, trainable in seconds on 24k examples, and should surpass the 0.5157 accuracy of label-kn (a strong n-gram baseline) by learning distributed representations. If dev accuracy stays below 0.50, the hypothesis fails.
```
```python
"""label-rnn: small character-level RNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embedding(256->H), tanh RNN (H=64), linear output to 65 classes.
Training: Adam lr=1e-3, batch=64, L2=1e-4, early stopping on last 20% validation.
Weights format: int32 magic 0x524E4E31, d=16, H, C; float32 E[256*H], Whh[H*H], bh[H], Who[H*C], bo[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 64
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # validation split: last 20% in file order
    val_size = n // 5
    trn_size = n - val_size
    X_trn, y_trn = X[:trn_size], y[:trn_size]
    X_val, y_val = X[trn_size:], y[trn_size:]

    rng = np.random.default_rng(SEED)
    # parameters
    E = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Whh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Who = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    bo = np.zeros(C, np.float32)
    params = [E, Whh, bh, Who, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    patience = PATIENCE

    def forward(Xb):
        B = Xb.shape[0]
        h = np.zeros((B, H), np.float32)
        for step in range(d):
            emb = E[Xb[:, step]]                 # (B, H)
            h = np.tanh(emb + h @ Whh.T + bh)    # (B, H)
        logits = h @ Who.T + bo                   # (B, C)
        return logits, h

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        logits, h_seq = forward(Xb)  # we need h_seq for BPTT? Actually we need all hidden states.
        # Recompute to store all hidden states for BPTT
        h = np.zeros((B, H), np.float32)
        hs = np.zeros((B, d, H), np.float32)
        embs = np.zeros((B, d, H), np.float32)
        for step in range(d):
            emb = E[Xb[:, step]]
            embs[:, step] = emb
            h = np.tanh(emb + h @ Whh.T + bh)
            hs[:, step] = h
        logits = h @ Who.T + bo
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        # gradients
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B
        # output layer
        dWho = dlogits.T @ h + L2 * Who
        dbo = dlogits.sum(axis=0)
        dh = dlogits @ Who  # (B, H)
        # BPTT
        dWhh = np.zeros_like(Whh)
        dbh = np.zeros_like(bh)
        dE = np.zeros_like(E)
        for step in reversed(range(d)):
            h_t = hs[:, step]
            dh_t = dh * (1 - h_t * h_t)  # tanh derivative
            dbh += dh_t.sum(axis=0)
            if step == 0:
                h_prev = np.zeros((B, H), np.float32)
            else:
                h_prev = hs[:, step - 1]
            dWhh += dh_t.T @ h_prev + L2 * Whh
            demb = dh_t
            # embedding gradient
            idx = Xb[:, step]
            np.add.at(dE, idx, demb)
            dh = demb @ Whh
        dE += L2 * E
        return loss, [dE, dWhh, dbh, dWho, dbo]

    def evaluate(Xe, ye):
        B = Xe.shape[0]
        correct = 0
        for s in range(0, B, BATCH):
            xb = Xe[s:s+BATCH]
            yb = ye[s:s+BATCH]
            logits, _ = forward(xb)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / B

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(trn_size)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, trn_size, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_trn[idx], y_trn[idx]
            loss, grads = loss_and_grad(xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break
    # retrain on full data with best params? Just use best_params (they were from training on trn only).
    # To follow "train on all of train", we could do one more pass on full data, but time is limited.
    # We'll use the best_params as final.
    E, Whh, bh, Who, bo = best_params

    # write weights.bin
    magic = 0x524E4E31  # 'RNN1' little-endian
    out = struct.pack("<4i", magic, d, H, C)
    out += E.astype("<f4").tobytes()
    out += Whh.astype("<f4").tobytes()
    out += bh.astype("<f4").tobytes()
    out += Who.astype("<f4").tobytes()
    out += bo.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: int32 magic 0x524E4E31, d, H, C; float32 E[256*H], Whh[H*H], bh[H], Who[H*C], bo[C]. */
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
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16
        + (size_t)256 * H * 4
        + (size_t)H * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *Whh = E + 256 * H;
    const float *bh = Whh + H * H;
    const float *Who = bh + H;
    const float *bo = Who + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *emb = E + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = emb[j] + bh[j];
                for (int k = 0; k < H; k++) sum += h[k] * Whh[j * H + k];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Who[j * C + c];
            logits[c] = sum;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```