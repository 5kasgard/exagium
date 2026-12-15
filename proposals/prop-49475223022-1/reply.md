```hypothesis
Family: label-rnn (vanilla RNN with character embeddings, trained via BPTT/Adam).
Why: Character-level language modeling benefits from sequential processing; an RNN captures long-range dependencies in the 16-byte context better than fixed-window n-grams or shallow MLPs. With sufficient hidden size and proper regularization, it should surpass interpolated Kneser-Ney (0.5157 dev accuracy).
Failure signal: If dev accuracy remains ≤0.5157 after tuning on the validation split, the model lacks capacity or the training dynamics are insufficient for this task.
```

```python
"""label-rnn: Vanilla RNN with embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (can be tuned on validation split)
SEED = 1
EMBED_DIM = 128
HIDDEN_DIM = 256
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 30
CLIP = 1.0
VAL_FRACTION = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_byte_to_class(class_chars):
    mapping = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def prepare_data(card, in_path, key_path, byte_to_class):
    X_bytes = np.frombuffer(b"".join(records(in_path)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(key_path)], dtype=np.int64)
    # map input bytes to class indices
    X = byte_to_class[X_bytes]
    # sanity: all mapped
    assert (X >= 0).all(), "Encountered byte not in vocabulary"
    return X, y

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    return exp / exp.sum(axis=1, keepdims=True)

def cross_entropy_loss(probs, targets):
    return -np.log(probs[np.arange(len(targets)), targets] + 1e-12).mean()

def accuracy(probs, targets):
    return (probs.argmax(axis=1) == targets).mean()

def rnn_forward(X_batch, params):
    """X_batch: (B, L) int32 class indices. Returns (probs, cache)"""
    embed, W_xh, W_hh, b_h, W_hy, b_y = params
    B, L = X_batch.shape
    H = HIDDEN_DIM
    h = np.zeros((B, H), dtype=np.float32)
    h_seq = np.zeros((B, L, H), dtype=np.float32)
    for t in range(L):
        x_emb = embed[X_batch[:, t]]  # (B, E)
        h = np.tanh(x_emb @ W_xh + h @ W_hh + b_h)
        h_seq[:, t] = h
    logits = h @ W_hy + b_y
    probs = softmax(logits)
    cache = (X_batch, h_seq)
    return probs, cache

def rnn_backward(cache, probs, targets, params):
    embed, W_xh, W_hh, b_h, W_hy, b_y = params
    X_batch, h_seq = cache
    B, L = X_batch.shape
    H = HIDDEN_DIM
    E = EMBED_DIM
    C = 65

    dlogits = probs.copy()
    dlogits[np.arange(B), targets] -= 1.0
    dlogits /= B

    # Output layer gradients
    h_last = h_seq[:, -1]
    dW_hy = h_last.T @ dlogits
    db_y = dlogits.sum(axis=0)
    dh = dlogits @ W_hy.T  # (B, H)

    # Initialize parameter gradients
    dW_xh = np.zeros_like(W_xh)
    dW_hh = np.zeros_like(W_hh)
    db_h = np.zeros_like(b_h)
    dembed = np.zeros_like(embed)

    # Backprop through time
    for t in reversed(range(L)):
        h_t = h_seq[:, t]
        dtanh = (1 - h_t**2) * dh
        db_h += dtanh.sum(axis=0)
        x_emb = embed[X_batch[:, t]]
        dW_xh += x_emb.T @ dtanh
        if t > 0:
            h_prev = h_seq[:, t-1]
            dW_hh += h_prev.T @ dtanh
            dh = dtanh @ W_hh.T
        else:
            # h_0 is zero, no gradient to h_0
            pass
        # embedding gradient
        dembed[X_batch[:, t]] += dtanh @ W_xh.T

    # L2 regularization gradients
    dW_xh += L2 * W_xh
    dW_hh += L2 * W_hh
    dW_hy += L2 * W_hy

    grads = [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]
    return grads

def init_params(rng, vocab_size=65):
    E, H, C = EMBED_DIM, HIDDEN_DIM, 65
    # Xavier initialization
    embed = (rng.uniform(-1, 1, (vocab_size, E)) * math.sqrt(6.0 / (vocab_size + E))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)
    return [embed, W_xh, W_hh, b_h, W_hy, b_y]

def adam_update(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def clip_grads(grads, max_norm=CLIP):
    total_norm = 0.0
    for g in grads:
        total_norm += np.sum(g * g)
    total_norm = math.sqrt(total_norm)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for g in grads:
            g *= scale

def evaluate(X, y, params, batch_size=1024):
    n = X.shape[0]
    total_loss, total_acc, total = 0.0, 0.0, 0
    for s in range(0, n, batch_size):
        Xb = X[s:s+batch_size]
        yb = y[s:s+batch_size]
        probs, _ = rnn_forward(Xb, params)
        total_loss += cross_entropy_loss(probs, yb) * len(yb)
        total_acc += accuracy(probs, yb) * len(yb)
        total += len(yb)
    return total_loss / total, total_acc / total

def train_loop(X_train, y_train, X_val, y_val, params, rng):
    n = X_train.shape[0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            probs, cache = rnn_forward(Xb, params)
            grads = rnn_backward(cache, probs, yb, params)
            clip_grads(grads)
            t += 1
            adam_update(params, grads, state, t)
        val_loss, val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
        # print(f"Epoch {epoch+1}: val_acc={val_acc:.4f}, best={best_val_acc:.4f}", file=sys.stderr)
    return best_params, best_val_acc

def save_weights(params, path):
    embed, W_xh, W_hh, b_h, W_hy, b_y = params
    magic = 0x524E4E01  # "RNN\1"
    d = 16  # context length
    E, H, C = EMBED_DIM, HIDDEN_DIM, 65
    # Expected size: magic(4) + 4*int32(16) + float32 arrays
    header = struct.pack("<5i", magic, d, E, H, C)
    body = (embed.astype("<f4").tobytes() +
            W_xh.astype("<f4").tobytes() +
            W_hh.astype("<f4").tobytes() +
            b_h.astype("<f4").tobytes() +
            W_hy.astype("<f4").tobytes() +
            b_y.astype("<f4").tobytes())
    open(path, "wb").write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_class = build_byte_to_class(class_chars)

    X, y = prepare_data(card, sys.argv[2], sys.argv[3], byte_to_class)
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    X_train, y_train = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    rng = np.random.default_rng(SEED)
    params = init_params(rng)

    # Train with early stopping on validation
    best_params, best_val_acc = train_loop(X_train, y_train, X_val, y_val, params, rng)
    # print(f"Best validation accuracy: {best_val_acc:.4f}", file=sys.stderr)

    # Retrain on full data with same number of epochs (or just use best_params)
    # For simplicity, we use the best_params from validation (they were trained on train split only).
    # To comply with "train on all of train", we do one more pass on full data starting from best_params.
    full_params = [p.copy() for p in best_params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in full_params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            probs, cache = rnn_forward(Xb, full_params)
            grads = rnn_backward(cache, probs, yb, full_params)
            clip_grads(grads)
            t += 1
            adam_update(full_params, grads, state, t)

    save_weights(full_params, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (raw). Output record: 1 byte (class index). */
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

/* Mapping from raw byte (0-255) to class index (0-64) based on card's class_chars */
static int build_byte_to_class(int *map) {
    const char *chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 256; i++) map[i] = 0;  // default to class 0 (newline)
    for (int i = 0; chars[i]; i++) {
        map[(unsigned char)chars[i]] = i;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20
        + 65L * E * 4
        + (long)E * H * 4
        + (long)H * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 65 * E;
    const float *W_xh = p; p += (long)E * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int byte_to_class[256];
    build_byte_to_class(byte_to_class);

    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            int cls = byte_to_class[xi[t]];
            const float *e = embed + (long)cls * E;
            // x_emb = e
            // h_new = tanh(x_emb @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_xh[(long)k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(long)k * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```