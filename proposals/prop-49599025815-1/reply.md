```hypothesis
A small character-level RNN with learned embeddings can model sequential dependencies in the 16-byte context more effectively than n-gram smoothers. By processing the context left-to-right with a recurrent hidden state, it captures variable-length patterns (e.g., "the ", "ing") that fixed-window feedforward models miss. If dev accuracy does not exceed 0.52 (label-kn's 0.5157), the approach fails for this task.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split, then train on all)
EMB_DIM = 32
HIDDEN = 128
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP = 5.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    vocab_size = card["classes"]          # 65
    ctx_len = card["input"]["bytes"]      # 16

    # Build byte->class index mapping (0..64)
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load data
    X_bytes = records(sys.argv[2])        # list of 16-byte sequences
    y_bytes = records(sys.argv[3])        # list of 1-byte targets

    n = len(X_bytes)
    X = np.zeros((n, ctx_len), dtype=np.int32)
    for i, seq in enumerate(X_bytes):
        for j, b in enumerate(seq):
            idx = byte_to_idx[b]
            if idx == -1:
                idx = 0  # fallback (should not happen)
            X[i, j] = idx
    y = np.array([byte_to_idx[b[0]] for b in y_bytes], dtype=np.int32)

    # Split off last 20% for validation (tuning split) — not used for final training
    # but we keep the same order; we will train on all data.
    # Deterministic shuffle for minibatching
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: [vocab_size, EMB_DIM]
    scale = math.sqrt(6.0 / (vocab_size + EMB_DIM))
    emb = rng.uniform(-scale, scale, (vocab_size, EMB_DIM)).astype(np.float32)

    # RNN: input->hidden, hidden->hidden, bias
    scale = math.sqrt(6.0 / (EMB_DIM + HIDDEN))
    W_xh = rng.uniform(-scale, scale, (EMB_DIM, HIDDEN)).astype(np.float32)
    scale = math.sqrt(6.0 / (HIDDEN + HIDDEN))
    W_hh = rng.uniform(-scale, scale, (HIDDEN, HIDDEN)).astype(np.float32)
    b_h = np.zeros(HIDDEN, dtype=np.float32)

    # Output: hidden->vocab
    scale = math.sqrt(6.0 / (HIDDEN + vocab_size))
    W_hy = rng.uniform(-scale, scale, (HIDDEN, vocab_size)).astype(np.float32)
    b_y = np.zeros(vocab_size, dtype=np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward_batch(Xb, yb):
        """Xb: (B, ctx_len), yb: (B,) -> loss, grads, correct count"""
        B = Xb.shape[0]
        # Embedding lookup
        x_emb = emb[Xb]                     # (B, ctx_len, EMB_DIM)
        h = np.zeros((B, HIDDEN), dtype=np.float32)
        # Store hidden states for BPTT
        hs = np.zeros((B, ctx_len, HIDDEN), dtype=np.float32)
        for step in range(ctx_len):
            x = x_emb[:, step, :]           # (B, EMB_DIM)
            h = np.tanh(x @ W_xh + h @ W_hh + b_h)
            hs[:, step, :] = h
        # Output from last hidden state
        logits = h @ W_hy + b_y             # (B, vocab_size)
        # Softmax + cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        correct = (probs.argmax(axis=1) == yb).sum()

        # Gradients
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        dW_hy = h.T @ dlogits + L2 * W_hy
        db_y = dlogits.sum(axis=0)

        dh = dlogits @ W_hy.T               # (B, HIDDEN)

        # BPTT
        dW_xh = np.zeros_like(W_xh)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        demb = np.zeros_like(emb)

        dh_next = np.zeros((B, HIDDEN), dtype=np.float32)
        for step in reversed(range(ctx_len)):
            h_t = hs[:, step, :]
            dh_t = dh + dh_next
            dt = dh_t * (1 - h_t * h_t)     # derivative of tanh
            # Gradients for this step
            x_t = x_emb[:, step, :]
            dW_xh += x_t.T @ dt
            if step > 0:
                h_prev = hs[:, step-1, :]
            else:
                h_prev = np.zeros((B, HIDDEN), dtype=np.float32)
            dW_hh += h_prev.T @ dt
            db_h += dt.sum(axis=0)
            # Backprop to embedding
            dx = dt @ W_xh.T
            idxs = Xb[:, step]
            np.add.at(demb, idxs, dx)
            # Backprop to previous hidden
            dh_next = dt @ W_hh.T

        dW_xh += L2 * W_xh
        dW_hh += L2 * W_hh

        grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]
        return loss, grads, correct

    # Training loop
    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        for s in range(0, n, BATCH):
            idx = indices[s:s+BATCH]
            Xb = X[idx]
            yb = y[idx]
            loss, grads, correct = forward_batch(Xb, yb)
            total_loss += loss * len(idx)
            total_correct += correct
            total_seen += len(idx)

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                # Gradient clipping
                g_norm = np.sqrt(np.sum(g * g))
                if g_norm > CLIP:
                    g *= CLIP / g_norm
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Optional: print progress (stderr)
        # sys.stderr.write(f"epoch {epoch+1}: loss={total_loss/total_seen:.4f}, acc={total_correct/total_seen:.4f}\n")

    # Pack weights for inference
    # Format: magic, vocab_size, emb_dim, hidden, ctx_len
    # then row-major float32 arrays: emb, W_xh, W_hh, b_h, W_hy, b_y
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<5i", magic, vocab_size, EMB_DIM, HIDDEN, ctx_len)
    body = (
        emb.astype("<f4").tobytes() +
        W_xh.astype("<f4").tobytes() +
        W_hh.astype("<f4").tobytes() +
        b_h.astype("<f4").tobytes() +
        W_hy.astype("<f4").tobytes() +
        b_y.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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

// Mapping from byte value (0..255) to class index (0..64), -1 for unknown
static const int8_t byte_to_class[256] = {
    ['\n'] = 0,  [' '] = 1,  ['!'] = 2,  ['$'] = 3,  ['&'] = 4,  ['\''] = 5,
    [','] = 6,  ['-'] = 7,  ['.'] = 8,  ['3'] = 9,  [':'] = 10, [';'] = 11,
    ['?'] = 12, ['A'] = 13, ['B'] = 14, ['C'] = 15, ['D'] = 16, ['E'] = 17,
    ['F'] = 18, ['G'] = 19, ['H'] = 20, ['I'] = 21, ['J'] = 22, ['K'] = 23,
    ['L'] = 24, ['M'] = 25, ['N'] = 26, ['O'] = 27, ['P'] = 28, ['Q'] = 29,
    ['R'] = 30, ['S'] = 31, ['T'] = 32, ['U'] = 33, ['V'] = 34, ['W'] = 35,
    ['X'] = 36, ['Y'] = 37, ['Z'] = 38, ['a'] = 39, ['b'] = 40, ['c'] = 41,
    ['d'] = 42, ['e'] = 43, ['f'] = 44, ['g'] = 45, ['h'] = 46, ['i'] = 47,
    ['j'] = 48, ['k'] = 49, ['l'] = 50, ['m'] = 51, ['n'] = 52, ['o'] = 53,
    ['p'] = 54, ['q'] = 55, ['r'] = 56, ['s'] = 57, ['t'] = 58, ['u'] = 59,
    ['v'] = 60, ['w'] = 61, ['x'] = 62, ['y'] = 63, ['z'] = 64
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int vocab = hd[1], emb_dim = hd[2], hidden = hd[3], ctx_len = hd[4];
    if (vocab != 65 || emb_dim != 32 || hidden != 128 || ctx_len != 16) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    size_t expected = 20 + 4L * (
        (long)vocab * emb_dim +
        (long)emb_dim * hidden +
        (long)hidden * hidden +
        hidden +
        (long)hidden * vocab +
        vocab
    );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)vocab * emb_dim;
    const float *W_xh = p; p += (long)emb_dim * hidden;
    const float *W_hh = p; p += (long)hidden * hidden;
    const float *b_h = p; p += hidden;
    const float *W_hy = p; p += (long)hidden * vocab;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden, sizeof(float));
    float *h_new = malloc(hidden * sizeof(float));
    float *logits = malloc(vocab * sizeof(float));
    float *emb_row = malloc(emb_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx_len); return 3; }

        // Reset hidden state
        memset(h, 0, hidden * sizeof(float));

        for (int step = 0; step < ctx_len; step++) {
            int idx = byte_to_class[xi[step]];
            if (idx < 0) idx = 0; // fallback

            // Embedding lookup
            const float *e = emb + (long)idx * emb_dim;
            // h_new = tanh(e * W_xh + h * W_hh + b_h)
            // Compute e * W_xh -> tmp
            for (int j = 0; j < hidden; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < emb_dim; k2++) sum += e[k2] * W_xh[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * W_hh[k2 * hidden + j];
                h_new[j] = tanhf(sum);
            }
            // swap
            float *tmp = h; h = h_new; h_new = tmp;
        }

        // Output logits = h * W_hy + b_y
        for (int c = 0; c < vocab; c++) {
            float sum = b_y[c];
            for (int j = 0; j < hidden; j++) sum += h[j] * W_hy[j * vocab + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < vocab; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(logits); free(emb_row);
    return 0;
}
```