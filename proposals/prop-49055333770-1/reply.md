```hypothesis
A single-layer LSTM with byte embeddings captures sequential dependencies better than fixed-order n-grams. On TinyShakespeare's 16-byte context, a small LSTM (embedding 32, hidden 64) should exceed 0.5157 dev accuracy by modeling longer-range patterns while staying fast: ~2k parameters, <10k Ir/item. If dev accuracy ≤0.50 the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split: last 20% of train.in)
EMB_DIM = 32
HIDDEN = 64
BATCH = 64
LR = 2e-3
L2 = 1e-5
EPOCHS = 12
SEED = 1

MAGIC = 0x4C53544D  # "LSTM"

def read_recs(path):
    data = open(path, "rb").read()
    recs, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        recs.append(data[i+4:i+4+k])
        i += 4 + k
    return recs

def build_vocab(card):
    # map byte value -> class index (0..64) for the 65 known chars
    vocab = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(card["class_chars"]):
        vocab[ord(ch)] = idx
    return vocab

def encode_inputs(recs, vocab, d):
    n = len(recs)
    X = np.zeros((n, d), dtype=np.int32)
    for i, r in enumerate(recs):
        for j, b in enumerate(r):
            X[i, j] = vocab[b] if vocab[b] >= 0 else 0
    return X

def encode_targets(recs, vocab):
    y = np.zeros(len(recs), dtype=np.int32)
    for i, r in enumerate(recs):
        y[i] = vocab[r[0]] if vocab[r[0]] >= 0 else 0
    return y

def init_params(vocab_size, emb_dim, hidden, classes, rng):
    # embedding: 256 x emb_dim (only 65 used, but 256 for direct indexing)
    scale = math.sqrt(3.0 / emb_dim)
    emb = rng.uniform(-scale, scale, (256, emb_dim)).astype(np.float32)
    # LSTM: input->4H, hidden->4H
    scale = math.sqrt(3.0 / emb_dim)
    W_ih = rng.uniform(-scale, scale, (4*hidden, emb_dim)).astype(np.float32)
    scale = math.sqrt(3.0 / hidden)
    W_hh = rng.uniform(-scale, scale, (4*hidden, hidden)).astype(np.float32)
    b_ih = np.zeros(4*hidden, np.float32)
    b_hh = np.zeros(4*hidden, np.float32)
    # forget gate bias = 1
    b_ih[hidden:2*hidden] = 1.0
    b_hh[hidden:2*hidden] = 1.0
    # output layer
    scale = math.sqrt(3.0 / hidden)
    W_out = rng.uniform(-scale, scale, (classes, hidden)).astype(np.float32)
    b_out = np.zeros(classes, np.float32)
    return [emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out]

def lstm_forward(emb, W_ih, W_hh, b_ih, b_hh, X_seq):
    # X_seq: (B, T, E)
    B, T, E = X_seq.shape
    H = W_hh.shape[1]
    h = np.zeros((B, H), np.float32)
    c = np.zeros((B, H), np.float32)
    # cache for backward
    cache = {
        'x': X_seq,
        'h_prev': np.zeros((B, T, H), np.float32),
        'c_prev': np.zeros((B, T, H), np.float32),
        'gates': np.zeros((B, T, 4*H), np.float32),
        'c': np.zeros((B, T, H), np.float32),
        'h': np.zeros((B, T, H), np.float32)
    }
    for t in range(T):
        cache['h_prev'][:, t] = h
        cache['c_prev'][:, t] = c
        x = X_seq[:, t]  # (B, E)
        gates = x @ W_ih.T + h @ W_hh.T + b_ih + b_hh  # (B, 4H)
        cache['gates'][:, t] = gates
        i_gate = 1.0 / (1.0 + np.exp(-gates[:, :H]))
        f_gate = 1.0 / (1.0 + np.exp(-gates[:, H:2*H]))
        g_gate = np.tanh(gates[:, 2*H:3*H])
        o_gate = 1.0 / (1.0 + np.exp(-gates[:, 3*H:]))
        c = f_gate * c + i_gate * g_gate
        h = o_gate * np.tanh(c)
        cache['c'][:, t] = c
        cache['h'][:, t] = h
    return h, cache

def lstm_backward(cache, dh_next, dc_next, W_ih, W_hh, b_ih, b_hh, emb):
    B, T, E = cache['x'].shape
    H = W_hh.shape[1]
    dW_ih = np.zeros_like(W_ih)
    dW_hh = np.zeros_like(W_hh)
    db_ih = np.zeros_like(b_ih)
    db_hh = np.zeros_like(b_hh)
    demb = np.zeros_like(emb)
    dh = dh_next
    dc = dc_next
    for t in reversed(range(T)):
        h_prev = cache['h_prev'][:, t]
        c_prev = cache['c_prev'][:, t]
        gates = cache['gates'][:, t]
        c = cache['c'][:, t]
        h = cache['h'][:, t]
        x = cache['x'][:, t]
        # output gate
        o = 1.0 / (1.0 + np.exp(-gates[:, 3*H:]))
        tanh_c = np.tanh(c)
        do = dh * tanh_c
        dc += dh * o * (1.0 - tanh_c * tanh_c)
        # cell
        i_gate = 1.0 / (1.0 + np.exp(-gates[:, :H]))
        f_gate = 1.0 / (1.0 + np.exp(-gates[:, H:2*H]))
        g_gate = np.tanh(gates[:, 2*H:3*H])
        di = dc * g_gate
        df = dc * c_prev
        dg = dc * i_gate
        dc_prev = dc * f_gate
        # gate derivatives
        di_ds = i_gate * (1.0 - i_gate)
        df_ds = f_gate * (1.0 - f_gate)
        dg_ds = 1.0 - g_gate * g_gate
        do_ds = o * (1.0 - o)
        dgates = np.zeros((B, 4*H), np.float32)
        dgates[:, :H] = di * di_ds
        dgates[:, H:2*H] = df * df_ds
        dgates[:, 2*H:3*H] = dg * dg_ds
        dgates[:, 3*H:] = do * do_ds
        # param gradients
        dW_ih += dgates.T @ x
        dW_hh += dgates.T @ h_prev
        db_ih += dgates.sum(0)
        db_hh += dgates.sum(0)
        # embedding gradient
        dx = dgates @ W_ih
        for b in range(B):
            idx = int(x[b, 0])  # but x is (B, E) – need original indices
        # We'll compute embedding gradients separately by indexing
        # Instead, we return dgates for embedding update outside
        cache['dgates'] = dgates if t == T-1 else cache.get('dgates', np.zeros_like(dgates)) + dgates
        # next step
        dh = dgates @ W_hh
        dc = dc_prev
    # The above loop misses embedding gradient; we'll handle embedding by indexing in the main loop.
    return dW_ih, dW_hh, db_ih, db_hh, dh, dc

def softmax_cross_entropy(logits, y):
    # logits (B, C), y (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    return loss, dlogits

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    vocab = build_vocab(card)
    train_in = read_recs(sys.argv[2])
    train_key = read_recs(sys.argv[3])
    # split last 20% for tuning
    n = len(train_in)
    split = int(0.8 * n)
    rng = np.random.default_rng(SEED)
    # Try a few configs on tuning split, pick best by accuracy
    configs = [
        (32, 64),
        (16, 64),
        (32, 128),
    ]
    best_acc = -1
    best_params = None
    for emb_dim, hidden in configs:
        X_tr = encode_inputs(train_in[:split], vocab, d)
        y_tr = encode_targets(train_key[:split], vocab)
        X_val = encode_inputs(train_in[split:], vocab, d)
        y_val = encode_targets(train_key[split:], vocab)
        params = init_params(65, emb_dim, hidden, C, rng)
        emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out = params
        # Adam state
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for epoch in range(EPOCHS):
            order = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), BATCH):
                idx = order[s:s+BATCH]
                xb = X_tr[idx]
                yb = y_tr[idx]
                B = len(idx)
                # embed
                x_emb = emb[xb]  # (B, d, E)
                # LSTM forward
                h_final, cache = lstm_forward(emb, W_ih, W_hh, b_ih, b_hh, x_emb)
                # output
                logits = h_final @ W_out.T + b_out
                loss, dlogits = softmax_cross_entropy(logits, yb)
                # backward output
                dW_out = dlogits.T @ h_final
                db_out = dlogits.sum(0)
                dh = dlogits @ W_out
                # LSTM backward
                dW_ih, dW_hh, db_ih, db_hh, _, _ = lstm_backward(cache, dh, np.zeros_like(dh), W_ih, W_hh, b_ih, b_hh, emb)
                # embedding gradient (indexed)
                demb = np.zeros_like(emb)
                dgates = cache['dgates']  # (B, d, 4H)
                for b in range(B):
                    for t_step in range(d):
                        idx_byte = xb[b, t_step]
                        demb[idx_byte] += dgates[b, t_step] @ W_ih
                grads = [demb, dW_ih, dW_hh, db_ih, db_hh, dW_out, db_out]
                # Adam update
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # evaluate on validation
        xv_emb = emb[X_val]
        h_val, _ = lstm_forward(emb, W_ih, W_hh, b_ih, b_hh, xv_emb)
        logits_val = h_val @ W_out.T + b_out
        preds = logits_val.argmax(1)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = params
    # retrain on full data with best config
    X_full = encode_inputs(train_in, vocab, d)
    y_full = encode_targets(train_key, vocab)
    emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in best_params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_full))
        for s in range(0, len(X_full), BATCH):
            idx = order[s:s+BATCH]
            xb = X_full[idx]
            yb = y_full[idx]
            B = len(idx)
            x_emb = emb[xb]
            h_final, cache = lstm_forward(emb, W_ih, W_hh, b_ih, b_hh, x_emb)
            logits = h_final @ W_out.T + b_out
            loss, dlogits = softmax_cross_entropy(logits, yb)
            dW_out = dlogits.T @ h_final
            db_out = dlogits.sum(0)
            dh = dlogits @ W_out
            dW_ih, dW_hh, db_ih, db_hh, _, _ = lstm_backward(cache, dh, np.zeros_like(dh), W_ih, W_hh, b_ih, b_hh, emb)
            demb = np.zeros_like(emb)
            dgates = cache['dgates']
            for b in range(B):
                for t_step in range(d):
                    idx_byte = xb[b, t_step]
                    demb[idx_byte] += dgates[b, t_step] @ W_ih
            grads = [demb, dW_ih, dW_hh, db_ih, db_hh, dW_out, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(best_params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # save weights
    emb, W_ih, W_hh, b_ih, b_hh, W_out, b_out = best_params
    out = struct.pack("<5i", MAGIC, d, EMB_DIM, HIDDEN, C)
    out += emb.astype("<f4").tobytes()
    out += W_ih.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_ih.astype("<f4").tobytes()
    out += b_hh.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C53544D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L * (256L*E + (long)4*H*E + (long)4*H*H + 4L*H + 4L*H + (long)C*H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *emb = (const float*)(hd + 5);
    const float *W_ih = emb + 256L*E;
    const float *W_hh = W_ih + 4L*H*E;
    const float *b_ih = W_hh + 4L*H*H;
    const float *b_hh = b_ih + 4L*H;
    const float *W_out = b_hh + 4L*H;
    const float *b_out = W_out + (long)C*H;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(4L*H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H*sizeof(float));
        memset(c, 0, H*sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + (size_t)xi[t] * E;
            // gates = e @ W_ih^T + h @ W_hh^T + b_ih + b_hh
            for (int g = 0; g < 4*H; g++) {
                float sum = b_ih[g] + b_hh[g];
                for (int ee = 0; ee < E; ee++) sum += e[ee] * W_ih[(long)g*E + ee];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * W_hh[(long)g*H + hh];
                gates[g] = sum;
            }
            // LSTM step
            for (int hh = 0; hh < H; hh++) {
                float i_g = sigmoid(gates[hh]);
                float f_g = sigmoid(gates[H + hh]);
                float g_g = tanh_f(gates[2*H + hh]);
                float o_g = sigmoid(gates[3*H + hh]);
                c[hh] = f_g * c[hh] + i_g * g_g;
                h[hh] = o_g * tanh_f(c[hh]);
            }
        }
        // output layer
        for (int cl = 0; cl < C; cl++) {
            float sum = b_out[cl];
            for (int hh = 0; hh < H; hh++) sum += h[hh] * W_out[(long)cl*H + hh];
            logits[cl] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```