```hypothesis
Family: label-hologram. Holographic reduced representations encode the 16-byte context via circular convolution of learned character embeddings with fixed sinusoidal position embeddings, capturing sequential n-gram structure in fixed dimension (d=64). A 2-layer MLP (128 hidden) decodes to 65 classes. Beats Kneser-Ney by learning distributed representations that generalize across contexts. Failure if dev accuracy < 0.45 (below label-gbdt), indicating insufficient capacity or optimization issues.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 64          # holographic dimension
H = 128         # MLP hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 30
LABEL_SMOOTH = 0.1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_byte_to_class(class_chars):
    """Map byte value (0-255) to class index (0-64). Unknown -> 0 (newline)."""
    tbl = np.zeros(256, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        tbl[ord(ch)] = idx
    return tbl

def sinusoidal_pos_emb(positions, d):
    """positions: (16,), returns (16, d)"""
    pe = np.zeros((len(positions), d), dtype=np.float32)
    for i, p in enumerate(positions):
        for k in range(d // 2):
            div = 10000 ** (2 * k / d)
            pe[i, 2*k] = math.sin(p / div)
            pe[i, 2*k+1] = math.cos(p / div)
    return pe

def precompute_conv_matrices(pos_emb):
    """pos_emb: (16, d) -> list of 16 matrices (d, d) where M_i[k,j] = pos_emb[i, (k-j)%d]"""
    d = pos_emb.shape[1]
    mats = []
    for i in range(16):
        M = np.zeros((d, d), dtype=np.float32)
        for k in range(d):
            for j in range(d):
                M[k, j] = pos_emb[i, (k - j) % d]
        mats.append(M)
    return mats

def softmax_cross_entropy_grad(logits, targets, label_smooth):
    """logits: (B, C), targets: (B,) int. Returns grad (B, C) and loss scalar."""
    B, C = logits.shape
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    # label smoothing
    smooth_targets = np.full((B, C), label_smooth / C, dtype=np.float32)
    smooth_targets[np.arange(B), targets] += 1.0 - label_smooth
    loss = -(smooth_targets * np.log(probs + 1e-12)).sum(axis=1).mean()
    grad = (probs - smooth_targets) / B
    return grad.astype(np.float32), float(loss)

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_class = build_byte_to_class(class_chars)
    C = card["classes"]  # 65
    d_bytes = card["input"]["bytes"]  # 16

    # Load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d_bytes)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Map input bytes to class indices
    X = byte_to_class[X_raw]  # (n, 16) int32

    # Fixed positional embeddings
    pos_emb = sinusoidal_pos_emb(np.arange(16), D)  # (16, D)
    conv_mats = precompute_conv_matrices(pos_emb)   # list of 16 (D, D)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    char_emb = rng.normal(0, 0.01, size=(C, D)).astype(np.float32)  # (65, 64)
    W1 = rng.normal(0, math.sqrt(2.0 / D), size=(H, D)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(C, H)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [char_emb, W1, b1, W2, b2]
    param_names = ["char_emb", "W1", "b1", "W2", "b2"]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    indices = np.arange(n)

    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n, BATCH):
            idx = indices[start:start+BATCH]
            B = len(idx)
            xb = X[idx]      # (B, 16)
            yb = y[idx]      # (B,)

            # Forward: holographic encoding
            h = np.zeros((B, D), dtype=np.float32)
            for i in range(16):
                c = xb[:, i]                 # (B,)
                emb = char_emb[c]            # (B, D)
                h += emb @ conv_mats[i].T    # (B, D)

            # MLP forward
            a = h @ W1.T + b1                # (B, H)
            h_relu = np.maximum(a, 0)
            logits = h_relu @ W2.T + b2      # (B, C)

            # Loss and grad on logits
            dlogits, loss = softmax_cross_entropy_grad(logits, yb, LABEL_SMOOTH)
            epoch_loss += loss
            batches += 1

            # Backprop MLP
            dW2 = dlogits.T @ h_relu + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh_relu = dlogits @ W2
            da = dh_relu * (a > 0)
            dW1 = da.T @ h + L2 * W1
            db1 = da.sum(axis=0)
            dh = da @ W1                     # (B, D)

            # Backprop holographic: accumulate grad_char_emb
            dchar_emb = np.zeros_like(char_emb)
            for i in range(16):
                c = xb[:, i]                 # (B,)
                # dh @ conv_mats[i]  -> (B, D)
                grad_emb = dh @ conv_mats[i]
                np.add.at(dchar_emb, c, grad_emb)
            dchar_emb += L2 * char_emb

            grads = [dchar_emb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        if epoch % 5 == 0:
            print(f"epoch {epoch} loss {epoch_loss/batches:.4f}", file=sys.stderr)

    # Export weights
    # Magic: 'HOLG' = 0x474C4F48 little endian
    magic = 0x474C4F48
    out = struct.pack("<5i", magic, D, H, C, 65)  # 65 = vocab size
    out += char_emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x474C4F48) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], vocab = hd[4];
    if (C != 65 || vocab != 65 || D != 64 || H != 128) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 +
        (size_t)vocab * D * 4 +
        (size_t)H * D * 4 + H * 4 +
        (size_t)C * H * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *p = (float *)(hd + 5);
    float *char_emb = p; p += vocab * D;
    float *W1 = p; p += H * D;
    float *b1 = p; p += H;
    float *W2 = p; p += C * H;
    float *b2 = p;

    // Byte to class mapping (matches train.py)
    static uint8_t byte_to_class[256];
    memset(byte_to_class, 0, 256);
    const char *class_chars =
        "\n !$\&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) byte_to_class[(unsigned char)class_chars[i]] = i;

    // Sinusoidal position embeddings (16, D)
    float pos_emb[16][64];
    for (int i = 0; i < 16; i++) {
        for (int k = 0; k < 32; k++) {
            float div = powf(10000.0f, 2.0f * k / 64.0f);
            pos_emb[i][2*k] = sinf(i / div);
            pos_emb[i][2*k+1] = cosf(i / div);
        }
    }

    // Precompute convolution matrices: conv_mats[i][k][j] = pos_emb[i][(k-j)%D]
    float conv_mats[16][64][64];
    for (int i = 0; i < 16; i++) {
        for (int k = 0; k < 64; k++) {
            for (int j = 0; j < 64; j++) {
                conv_mats[i][k][j] = pos_emb[i][(k - j) & 63];
            }
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[64], a[128], h_relu[128], logits[65];

    for (long item = 0; item < N; item++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", item, k); return 3; }

        // Holographic encoding
        memset(h, 0, sizeof(h));
        for (int i = 0; i < 16; i++) {
            int c = byte_to_class[xi[i]];
            const float *emb = char_emb + c * 64;
            for (int kk = 0; kk < 64; kk++) {
                float sum = 0.0f;
                for (int j = 0; j < 64; j++) {
                    sum += emb[j] * conv_mats[i][kk][j];
                }
                h[kk] += sum;
            }
        }

        // MLP: h (64) -> ReLU(W1 h + b1) (128) -> W2 h_relu + b2 (65)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + u * D;
            for (int kk = 0; kk < D; kk++) sum += w[kk] * h[kk];
            a[u] = sum;
            h_relu[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + c * H;
            for (int u = 0; u < H; u++) sum += w[u] * h_relu[u];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```