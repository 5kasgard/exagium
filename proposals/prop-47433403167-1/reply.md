```hypothesis
A tiny LSTM (64-dim embeddings, 64 hidden units, 1 layer) processes the 16-byte context sequentially,
capturing variable-length dependencies that fixed-order n-grams miss. Its continuous representations
generalize better on the small tinyshakespeare training set (24k examples). Inference runs 16
steps of a 64-unit LSTM (~500k FLOPs/item), far cheaper than kNN or GBDT. If dev accuracy does not
exceed 0.5157 (Kneser-Ney), the model capacity is insufficient for this data scale.
```
```python
"""label-tinylstm: minimal LSTM language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x4C53544D ('MLST'), vocab=65, embed=64, hidden=64, layers=1
  float32 embed[vocab][embed]
  float32 W_ih[4*hidden][embed], W_hh[4*hidden][hidden]
  float32 b_ih[4*hidden], b_hh[4*hidden]
  float32 W_out[vocab][hidden], b_out[vocab]"""
import json, math, struct, sys

import numpy as np

SEED = 1
EMBED_DIM = 64
HIDDEN_DIM = 64
BATCH = 128
LR = 1e-3
EPOCHS = 80
CLIP = 1.0


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    vocab = card["classes"]
    ctx_len = card["input"]["bytes"]
    assert ctx_len == 16

    X_bytes = b"".join(read_records(sys.argv[2]))
    y_bytes = b"".join(r[:1] for r in read_records(sys.argv[3]))
    n = len(y_bytes)
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, ctx_len)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)

    rng = np.random.default_rng(SEED)

    # params
    embed = (rng.normal(0, 0.02, (vocab, EMBED_DIM))).astype(np.float32)
    # LSTM: i,f,g,o gates concatenated
    W_ih = (rng.normal(0, 0.02, (4 * HIDDEN_DIM, EMBED_DIM))).astype(np.float32)
    W_hh = (rng.normal(0, 0.02, (4 * HIDDEN_DIM, HIDDEN_DIM))).astype(np.float32)
    b_ih = np.zeros(4 * HIDDEN_DIM, np.float32)
    b_hh = np.zeros(4 * HIDDEN_DIM, np.float32)
    # forget gate bias = 1 helps initially
    b_ih[HIDDEN_DIM:2 * HIDDEN_DIM] = 1.0
    W_out = (rng.normal(0, 0.02, (vocab, HIDDEN_DIM))).astype(np.float32)
    b_out = np.zeros(vocab, np.float32)

    params = [embed, W_ih, W_hh, b_ih, b_hh, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def lstm_step(x, h, c):
        # x: (B, E), h: (B, H), c: (B, H)
        gates = x @ W_ih.T + h @ W_hh.T + b_ih + b_hh  # (B, 4H)
        i_gate = 1 / (1 + np.exp(-gates[:, :HIDDEN_DIM]))
        f_gate = 1 / (1 + np.exp(-gates[:, HIDDEN_DIM:2 * HIDDEN_DIM]))
        g_gate = np.tanh(gates[:, 2 * HIDDEN_DIM:3 * HIDDEN_DIM])
        o_gate = 1 / (1 + np.exp(-gates[:, 3 * HIDDEN_DIM:]))
        c_new = f_gate * c + i_gate * g_gate
        h_new = o_gate * np.tanh(c_new)
        return h_new, c_new, (i_gate, f_gate, g_gate, o_gate, gates)

    def forward(X_batch):
        B = X_batch.shape[0]
        h = np.zeros((B, HIDDEN_DIM), np.float32)
        c = np.zeros((B, HIDDEN_DIM), np.float32)
        caches = []
        for t_step in range(ctx_len):
            x_emb = embed[X_batch[:, t_step]]  # (B, E)
            h, c, cache = lstm_step(x_emb, h, c)
            caches.append((x_emb, h.copy(), c.copy(), cache))
        logits = h @ W_out.T + b_out  # (B, V)
        return logits, caches, h

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        probs /= len(y_batch)
        return loss, probs.astype(np.float32)

    def backward(probs, caches, y_batch):
        B = probs.shape[0]
        # output layer grads
        dW_out = probs.T @ caches[-1][1]  # (V, H)
        db_out = probs.sum(axis=0)
        dh_next = probs @ W_out  # (B, H)
        dc_next = np.zeros((B, HIDDEN_DIM), np.float32)

        grads = [np.zeros_like(p) for p in params]
        grads[5] = dW_out
        grads[6] = db_out

        # backprop through time
        for t_step in reversed(range(ctx_len)):
            x_emb, h, c, (i_gate, f_gate, g_gate, o_gate, gates) = caches[t_step]
            h_prev = caches[t_step - 1][1] if t_step > 0 else np.zeros((B, HIDDEN_DIM), np.float32)
            c_prev = caches[t_step - 1][2] if t_step > 0 else np.zeros((B, HIDDEN_DIM), np.float32)

            do = dh_next * np.tanh(c)
            dc = dh_next * o_gate * (1 - np.tanh(c) ** 2) + dc_next

            di = dc * g_gate
            df = dc * c_prev
            dg = dc * i_gate

            di *= i_gate * (1 - i_gate)
            df *= f_gate * (1 - f_gate)
            dg *= (1 - g_gate ** 2)
            do *= o_gate * (1 - o_gate)

            dgates = np.hstack([di, df, dg, do])  # (B, 4H)

            # param grads
            grads[1] += dgates.T @ x_emb          # W_ih
            grads[2] += dgates.T @ h_prev         # W_hh
            grads[3] += dgates.sum(axis=0)        # b_ih
            grads[4] += dgates.sum(axis=0)        # b_hh
            grads[0][X_batch[:, t_step]] += dgates @ W_ih  # embed

            # propagate to previous step
            dh_next = dgates @ W_hh
            dc_next = dc * f_gate

        return grads

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = X[idx], y[idx]
            logits, caches, _ = forward(X_batch)
            loss, probs = softmax_cross_entropy(logits, y_batch)
            grads = backward(probs, caches, y_batch)
            epoch_loss += loss
            batches += 1

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g = np.clip(g, -CLIP, CLIP)
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {epoch_loss / batches:.4f}", file=sys.stderr)

    # pack weights
    magic = 0x4C53544D  # 'MLST'
    header = struct.pack("<5i", magic, vocab, EMBED_DIM, HIDDEN_DIM, 1)
    blob = (header +
            embed.astype("<f4").tobytes() +
            W_ih.astype("<f4").tobytes() +
            W_hh.astype("<f4").tobytes() +
            b_ih.astype("<f4").tobytes() +
            b_hh.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() +
            b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```
```c
/* label-tinylstm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes context. Output record: 1 byte predicted class (0..64). */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4C53544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int vocab = hd[1], embed_dim = hd[2], hidden_dim = hd[3], layers = hd[4];
    if (vocab != 65 || embed_dim != 64 || hidden_dim != 64 || layers != 1) {
        fprintf(stderr, "unexpected dims\n"); return 3; }
    const int H = hidden_dim, E = embed_dim, V = vocab, F = 4 * H;
    long expected = 20L + 4L * ((long)V * E + (long)F * E + (long)F * H + F + F + (long)V * H + V);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += V * E;
    const float *W_ih = p; p += F * E;
    const float *W_hh = p; p += F * H;
    const float *b_ih = p; p += F;
    const float *b_hh = p; p += F;
    const float *W_out = p; p += V * H;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(F * sizeof(float));
    float *logits = malloc(V * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));

        for (int t = 0; t < 16; t++) {
            const float *e = embed + xi[t] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // gates = x_emb @ W_ih^T + h @ W_hh^T + b_ih + b_hh
            for (int f = 0; f < F; f++) {
                float sum = b_ih[f] + b_hh[f];
                for (int j = 0; j < E; j++) sum += x_emb[j] * W_ih[f * E + j];
                for (int j = 0; j < H; j++) sum += h[j] * W_hh[f * H + j];
                gates[f] = sum;
            }

            for (int j = 0; j < H; j++) {
                float i_gate = sigmoid(gates[j]);
                float f_gate = sigmoid(gates[H + j]);
                float g_gate = tanhf(gates[2 * H + j]);
                float o_gate = sigmoid(gates[3 * H + j]);
                c[j] = f_gate * c[j] + i_gate * g_gate;
                h[j] = o_gate * tanhf(c[j]);
            }
        }

        for (int v = 0; v < V; v++) {
            float sum = b_out[v];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[v * H + j];
            logits[v] = sum;
        }

        unsigned char best = 0;
        for (int v = 1; v < V; v++) if (logits[v] > logits[best]) best = (unsigned char)v;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```