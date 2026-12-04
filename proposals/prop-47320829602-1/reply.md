```hypothesis
Family: label-rnn (vanilla RNN with embeddings). The 16-byte context is a short character sequence; a recurrent model can capture sequential dependencies better than n-grams or fixed-window MLPs. A small RNN (embed=32, hidden=64) has ~12k parameters, trains in seconds on 24k examples, and runs fast at inference (16 steps of matrix-vector multiplies). If dev accuracy does not exceed 0.5157 (label‑kn) or inference cost exceeds label‑linear (≈7k Ir/item), the approach fails.
```

```python
"""label-rnn: Vanilla RNN with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic=0x524E4E01, V, D, H, C
  uint8  map[256]  (byte value -> class index 0..C-1, 0 for unknown)
  float32 emb[V*D], W_xh[D*H], W_hh[H*H], b_h[H], W_out[H*C], b_out[C]
"""
import json, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
EMBED_DIM = 32
HIDDEN_DIM = 64
L2 = 1e-5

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
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # Build byte->class index map (0..64), unknown -> 0
    byte_to_class = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # class indices 0..64
    N = X_bytes.shape[0]

    # Convert input bytes to class indices
    X = byte_to_class[X_bytes]   # (N, 16) values in 0..64
    V = 65                       # vocabulary size (classes)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (V, EMBED_DIM))).astype(np.float32)
    W_xh = (rng.normal(0, np.sqrt(2.0 / (EMBED_DIM + HIDDEN_DIM)), (EMBED_DIM, HIDDEN_DIM))).astype(np.float32)
    W_hh = (rng.normal(0, np.sqrt(2.0 / (HIDDEN_DIM + HIDDEN_DIM)), (HIDDEN_DIM, HIDDEN_DIM))).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W_out = (rng.normal(0, np.sqrt(2.0 / (HIDDEN_DIM + C)), (HIDDEN_DIM, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [emb, W_xh, W_hh, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward_batch(x_idx, h_prev):
        """x_idx: (B, 16) int32, h_prev: (B, H) float32 -> logits (B, C), h_last (B, H)"""
        B = x_idx.shape[0]
        h = h_prev.copy()
        for step in range(d):
            e = emb[x_idx[:, step]]          # (B, D)
            h = np.tanh(e @ W_xh + h @ W_hh + b_h)
        logits = h @ W_out + b_out
        return logits, h

    def loss_and_grad(x_idx, y_true, h_prev):
        B = x_idx.shape[0]
        # forward with stored activations for BPTT
        h_states = np.zeros((B, d+1, HIDDEN_DIM), dtype=np.float32)
        h_states[:, 0] = h_prev
        e_states = np.zeros((B, d, EMBED_DIM), dtype=np.float32)
        for step in range(d):
            e = emb[x_idx[:, step]]
            e_states[:, step] = e
            h_states[:, step+1] = np.tanh(e @ W_xh + h_states[:, step] @ W_hh + b_h)
        h_last = h_states[:, -1]
        logits = h_last @ W_out + b_out
        # softmax + cross entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_true] + 1e-12).mean()
        # gradient on logits
        dlogits = probs
        dlogits[np.arange(B), y_true] -= 1.0
        dlogits /= B
        # gradients
        dW_out = h_last.T @ dlogits
        db_out = dlogits.sum(axis=0)
        dh_last = dlogits @ W_out.T
        # BPTT
        dW_xh = np.zeros_like(W_xh)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        demb = np.zeros_like(emb)
        dh_next = dh_last
        for step in reversed(range(d)):
            h_t = h_states[:, step+1]
            h_prev_t = h_states[:, step]
            e_t = e_states[:, step]
            dtanh = (1 - h_t * h_t) * dh_next
            dW_xh += e_t.T @ dtanh
            dW_hh += h_prev_t.T @ dtanh
            db_h += dtanh.sum(axis=0)
            demb[x_idx[:, step]] += dtanh @ W_xh.T
            dh_next = dtanh @ W_hh.T
        # L2 regularization gradients
        dW_xh += L2 * W_xh
        dW_hh += L2 * W_hh
        dW_out += L2 * W_out
        grads = [demb, dW_xh, dW_hh, db_h, dW_out, db_out]
        return loss, grads, h_last

    # Training loop
    h_zero = np.zeros((BATCH, HIDDEN_DIM), dtype=np.float32)
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            if len(idx) < BATCH:
                # pad with first samples (deterministic)
                pad = np.concatenate([idx, order[:BATCH - len(idx)]])
                idx = pad
            x_batch = X[idx]
            y_batch = y[idx]
            loss, grads, h_last = loss_and_grad(x_batch, y_batch, h_zero[:len(idx)])
            epoch_loss += loss * len(idx)
            n_batches += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # optional: print progress
        # print(f"epoch {epoch+1} loss {epoch_loss/N:.4f}", file=sys.stderr)

    # Write weights.bin
    magic = 0x524E4E01  # 'RNN\x01'
    header = struct.pack("<5I", magic, V, EMBED_DIM, HIDDEN_DIM, C)
    map_bytes = byte_to_class.tobytes()
    emb_bytes = emb.astype("<f4").tobytes()
    W_xh_bytes = W_xh.astype("<f4").tobytes()
    W_hh_bytes = W_hh.astype("<f4").tobytes()
    b_h_bytes = b_h.astype("<f4").tobytes()
    W_out_bytes = W_out.astype("<f4").tobytes()
    b_out_bytes = b_out.astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(map_bytes)
        f.write(emb_bytes)
        f.write(W_xh_bytes)
        f.write(W_hh_bytes)
        f.write(b_h_bytes)
        f.write(W_out_bytes)
        f.write(b_out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hd = (uint32_t *)w;
    if (hd[0] != 0x524E4E01) { fprintf(stderr, "bad magic\n"); return 3; }
    int V = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (V != 65 || C != 65 || D != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // map[256] follows header (5 uint32 = 20 bytes)
    const unsigned char *map = w + 20;
    // float arrays after map (256 bytes)
    const float *emb = (const float *)(w + 20 + 256);
    const float *W_xh = emb + (size_t)V * D;
    const float *W_hh = W_xh + (size_t)D * H;
    const float *b_h = W_hh + (size_t)H * H;
    const float *W_out = b_h + H;
    const float *b_out = W_out + (size_t)H * C;

    // validate total size
    size_t expected = 20 + 256
        + (size_t)V * D * 4
        + (size_t)D * H * 4
        + (size_t)H * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * H); // for matrix-vector products

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // init hidden state to zero
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < 16; step++) {
            // embedding lookup
            const float *e = emb + (size_t)map[xi[step]] * D;
            // tmp = e @ W_xh  (1 x D) * (D x H) -> (H)
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int d = 0; d < D; d++) sum += e[d] * W_xh[d * H + j];
                tmp[j] = sum;
            }
            // h = h @ W_hh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                tmp[j] += sum + b_h[j];
            }
            // tanh
            for (int j = 0; j < H; j++) h[j] = tanhf(tmp[j]);
        }

        // output layer: logits = h @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(logits); free(tmp);
    return 0;
}
```