```hypothesis
We propose "label-embedmlp": a neural network with shared byte embeddings (256 × E) followed by a one-hidden-layer MLP (ReLU) and a linear output. By learning distributed representations of characters, the model captures similarities and nonlinear context interactions that n-gram models miss. With E=32, H=128, trained with Adam (lr=3e-3, L2=1e-4) on 24k examples, we expect dev accuracy > 0.5157 (beating label-kn). If dev accuracy ≤ 0.5157, the hypothesis fails.
```

```python
"""label-embedmlp: shared byte embeddings + one-hidden-layer MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H = 128         # hidden layer size (0 for linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D424C  # "EMBL" in little-endian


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
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
        param_names = ['emb', 'W1', 'b1', 'W2', 'b2']
    else:
        W_out = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [emb, W_out, b_out]
        param_names = ['emb', 'W_out', 'b_out']

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        s = (step % steps_per_epoch) * BATCH
        idx = order[s:s + BATCH]
        if len(idx) == 0:
            continue
        xb = X[idx]          # (B, d)
        yb = y[idx]          # (B,)

        # Forward: gather embeddings and concatenate
        # emb[xb] -> (B, d, E) -> (B, d*E)
        emb_seq = emb[xb].reshape(len(idx), d * E)

        if H:
            hidden = emb_seq @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2
        else:
            logits = emb_seq @ W_out + b_out

        # Softmax cross-entropy gradient
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        grad_logits = (probs / len(yb)).astype(np.float32)

        # Backprop
        if H:
            grad_W2 = hidden_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = emb_seq.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            grad_emb_seq = grad_hidden @ W1.T
        else:
            grad_W_out = emb_seq.T @ grad_logits
            grad_b_out = grad_logits.sum(axis=0)
            grad_emb_seq = grad_logits @ W_out.T

        # Gradient w.r.t. embeddings: scatter-add
        grad_emb = np.zeros_like(emb)
        # grad_emb_seq is (B, d*E) -> reshape to (B, d, E)
        grad_emb_seq_3d = grad_emb_seq.reshape(len(idx), d, E)
        # For each position, add gradients to emb at indices xb[:, pos]
        for pos in range(d):
            np.add.at(grad_emb, xb[:, pos], grad_emb_seq_3d[:, pos, :])

        # Collect gradients with L2 regularization on weights (not biases)
        if H:
            grads = [grad_emb + L2 * emb,
                     grad_W1 + L2 * W1, grad_b1,
                     grad_W2 + L2 * W2, grad_b2]
        else:
            grads = [grad_emb + L2 * emb,
                     grad_W_out + L2 * W_out, grad_b_out]

        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, E, H, C
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    out = bytearray(header)
    out += emb.astype("<f4").tobytes()
    if H:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += W_out.astype("<f4").tobytes()
        out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic(4), d, E, H, C; then emb[256*E]; if H>0: W1[d*E*H], b1[H], W2[H*C], b2[C]; else: W_out[d*E*C], b_out[C]. All float32 little-endian. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad header values\n"); return 3; }

    size_t expected = 20;
    expected += 256L * E;                 // emb
    if (H) {
        expected += (long)d * E * H;      // W1
        expected += H;                    // b1
        expected += (long)H * C;          // W2
        expected += C;                    // b2
    } else {
        expected += (long)d * E * C;      // W_out
        expected += C;                    // b_out
    }
    expected *= sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1, *b1, *W2, *b2, *W_out, *b_out;
    if (H) {
        W1 = emb + 256 * E;
        b1 = W1 + (long)d * E * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W_out = emb + 256 * E;
        b_out = W_out + (long)d * E * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        if (H) {
            // hidden = relu(concat * W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden * W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = concat * W_out + b_out
            for (int c = 0; c < C; c++) {
                float sum = b_out[c];
                for (int k = 0; k < d * E; k++) sum += concat[k] * W_out[(long)k * C + c];
                logits[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(concat);
    free(hidden);
    free(logits);
    return 0;
}
```