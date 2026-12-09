```hypothesis
We propose a simple recurrent neural network (RNN) with an embedding layer that processes the 16-byte context sequentially. This captures sequential dependencies that n-gram and bag-of-words models miss. The hidden size is chosen on the tuning split (last 20% of train.in). If dev accuracy does not exceed 0.5157, the RNN capacity or training regimen is insufficient for this dataset size.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 30
HIDDEN_SIZES = [32, 64, 128]  # tuned on last 20% of train.in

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
    class_chars = card["class_chars"]
    # map byte value -> class index (0..C-1)
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx
    # unknown bytes map to 0 (newline)
    byte_to_class[byte_to_class == -1] = 0

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # convert input bytes to class indices
    X = byte_to_class[X_bytes]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    def init_params(H):
        # emb: (C, H), W_hh: (H, H), b_h: (H,), W_hy: (H, C), b_y: (C,)
        scale = math.sqrt(6.0 / (C + H))
        emb = rng.uniform(-scale, scale, (C, H)).astype(np.float32)
        scale = math.sqrt(6.0 / (H + H))
        W_hh = rng.uniform(-scale, scale, (H, H)).astype(np.float32)
        b_h = np.zeros(H, np.float32)
        scale = math.sqrt(6.0 / (H + C))
        W_hy = rng.uniform(-scale, scale, (H, C)).astype(np.float32)
        b_y = np.zeros(C, np.float32)
        return [emb, W_hh, b_h, W_hy, b_y]

    def forward(params, Xb):
        emb, W_hh, b_h, W_hy, b_y = params
        B, T = Xb.shape
        H = b_h.shape[0]
        h = np.zeros((B, H), np.float32)
        hs = [h.copy()]
        for t in range(T):
            x_emb = emb[Xb[:, t]]          # (B, H)
            h = np.tanh(x_emb + h @ W_hh.T + b_h)
            hs.append(h.copy())
        logits = hs[-1] @ W_hy.T + b_y     # (B, C)
        return logits, hs

    def loss_and_grad(params, Xb, yb):
        emb, W_hh, b_h, W_hy, b_y = params
        B, T = Xb.shape
        H = b_h.shape[0]
        logits, hs = forward(params, Xb)
        # softmax cross-entropy
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        # gradients
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B
        # output layer
        dW_hy = hs[-1].T @ dlogits
        db_y = dlogits.sum(axis=0)
        dh = dlogits @ W_hy
        # backprop through time
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        d_emb = np.zeros_like(emb)
        for t in reversed(range(T)):
            h_t = hs[t+1]
            h_prev = hs[t]
            dtanh = (1 - h_t * h_t) * dh
            dW_hh += h_prev.T @ dtanh
            db_h += dtanh.sum(axis=0)
            # embedding gradient for this time step
            x_idx = Xb[:, t]
            np.add.at(d_emb, x_idx, dtanh)
            dh = dtanh @ W_hh
        # L2 regularization
        for p, dp in zip(params, [d_emb, dW_hh, db_h, dW_hy, db_y]):
            dp += L2 * p
        return loss, [d_emb, dW_hh, db_h, dW_hy, db_y]

    def evaluate(params, Xv, yv):
        logits, _ = forward(params, Xv)
        preds = logits.argmax(axis=1)
        return (preds == yv).mean()

    best_H = HIDDEN_SIZES[0]
    best_val_acc = -1.0
    for H in HIDDEN_SIZES:
        params = init_params(H)
        # Adam state
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(MAX_EPOCHS):
            order = rng.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X_train[idx], y_train[idx]
                loss, grads = loss_and_grad(params, Xb, yb)
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(params, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_H = H
            best_params = [p.copy() for p in params]

    # retrain on full data with best_H
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(params, Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # format: magic(4), H(4), C(4), d(4), then float32 arrays in order:
    # emb (C*H), W_hh (H*H), b_h (H), W_hy (H*C), b_y (C)
    emb, W_hh, b_h, W_hy, b_y = params
    H = best_H
    magic = 0x524E4E31  # '1NNR'
    total_floats = C*H + H*H + H + H*C + C
    expected_bytes = 16 + 4 * total_floats
    out = struct.pack("<4i", magic, H, C, d)
    out += emb.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    assert len(out) == expected_bytes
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

// mapping from byte value (0..255) to class index (0..64) for tinyshakespeare
static const int8_t byte_to_class[256] = {
    [10] = 0,   // '\n'
    [32] = 1,   // ' '
    [33] = 2,   // '!'
    [36] = 3,   // '$'
    [38] = 4,   // '&'
    [39] = 5,   // '\''
    [44] = 6,   // ','
    [45] = 7,   // '-'
    [46] = 8,   // '.'
    [51] = 9,   // '3'
    [58] = 10,  // ':'
    [59] = 11,  // ';'
    [63] = 12,  // '?'
    [65] = 13,  // 'A'
    [66] = 14,  // 'B'
    [67] = 15,  // 'C'
    [68] = 16,  // 'D'
    [69] = 17,  // 'E'
    [70] = 18,  // 'F'
    [71] = 19,  // 'G'
    [72] = 20,  // 'H'
    [73] = 21,  // 'I'
    [74] = 22,  // 'J'
    [75] = 23,  // 'K'
    [76] = 24,  // 'L'
    [77] = 25,  // 'M'
    [78] = 26,  // 'N'
    [79] = 27,  // 'O'
    [80] = 28,  // 'P'
    [81] = 29,  // 'Q'
    [82] = 30,  // 'R'
    [83] = 31,  // 'S'
    [84] = 32,  // 'T'
    [85] = 33,  // 'U'
    [86] = 34,  // 'V'
    [87] = 35,  // 'W'
    [88] = 36,  // 'X'
    [89] = 37,  // 'Y'
    [90] = 38,  // 'Z'
    [97] = 39,  // 'a'
    [98] = 40,  // 'b'
    [99] = 41,  // 'c'
    [100] = 42, // 'd'
    [101] = 43, // 'e'
    [102] = 44, // 'f'
    [103] = 45, // 'g'
    [104] = 46, // 'h'
    [105] = 47, // 'i'
    [106] = 48, // 'j'
    [107] = 49, // 'k'
    [108] = 50, // 'l'
    [109] = 51, // 'm'
    [110] = 52, // 'n'
    [111] = 53, // 'o'
    [112] = 54, // 'p'
    [113] = 55, // 'q'
    [114] = 56, // 'r'
    [115] = 57, // 's'
    [116] = 58, // 't'
    [117] = 59, // 'u'
    [118] = 60, // 'v'
    [119] = 61, // 'w'
    [120] = 62, // 'x'
    [121] = 63, // 'y'
    [122] = 64, // 'z'
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], C = hd[2], d = hd[3];
    if (C != 65 || d != 16 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)C*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += (long)C * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // init hidden state to zero
        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < d; t++) {
            int idx = byte_to_class[xi[t]];
            const float *e = emb + (long)idx * H;
            // h = tanh(e + h * W_hh^T + b_h)
            // compute h * W_hh^T into tmp
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(long)j * H + k];
                tmp[j] = sum;
            }
            for (int j = 0; j < H; j++) {
                float val = e[j] + tmp[j];
                h[j] = tanhf(val);
            }
        }
        // logits = h * W_hy^T + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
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