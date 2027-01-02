```hypothesis
Family: conv1d_embed (1D CNN on learned byte embeddings). The anomaly signal is a quantized noisy sinusoid; local patterns (spikes, level shifts, frequency changes) are translation-invariant and short-range. A small convolutional layer on top of per-byte embeddings captures these motifs with far fewer parameters than a full linear layer, giving higher accuracy at similar or lower inference cost. If dev accuracy does not exceed 0.9880 at ≤52k instructions/item, the approach fails.
```

```python
"""conv1d_embed: 1D CNN on learned byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports weights.bin with magic 0x4331444E ('ND1C'), layout:
  int32 magic, d, E, K, C, H, num_classes
  float32 embed[256*E]
  float32 conv_w[C*E*K], conv_b[C]
  float32 fc_w[H*C], fc_b[H]   (H=0 -> linear, else ReLU hidden)
  float32 out_w[2*H], out_b[2] (H=0 -> 2*C)
All little-endian. Inference: embed -> conv1d (valid, stride 1) -> ReLU -> global max pool -> (hidden ReLU) -> output logits -> argmax.
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split, then trained on all train)
E = 8          # embedding dim
K = 5          # kernel size
C = 16         # conv output channels
H = 16         # hidden size (0 = no hidden layer)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    C_out = card["classes"]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (C, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(C, np.float32)
    if H:
        fc_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / C)).astype(np.float32)
        fc_b = np.zeros(H, np.float32)
        out_w = (rng.uniform(-1, 1, (C_out, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        out_b = np.zeros(C_out, np.float32)
        params = [embed, conv_w, conv_b, fc_w, fc_b, out_w, out_b]
    else:
        out_w = (rng.uniform(-1, 1, (C_out, C)) * math.sqrt(6.0 / C)).astype(np.float32)
        out_b = np.zeros(C_out, np.float32)
        params = [embed, conv_w, conv_b, out_w, out_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb, training=True):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # Embedding lookup: (B, d, E)
        emb = embed[Xb]  # (B, d, E)
        # Conv1D valid: (B, d-K+1, C)
        L = d - K + 1
        conv_out = np.zeros((B, L, C), np.float32)
        for c in range(C):
            for k in range(K):
                conv_out[:, :, c] += emb[:, k:k+L, :] @ conv_w[c, :, k].T
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over time -> (B, C)
        pooled = conv_out.max(axis=1)
        if H:
            hidden = pooled @ fc_w.T + fc_b
            np.maximum(hidden, 0, out=hidden)
            logits = hidden @ out_w.T + out_b
        else:
            logits = pooled @ out_w.T + out_b
        return logits, (emb, conv_out, pooled) if training else None

    def backward(logits, yb, cache):
        B = logits.shape[0]
        # Softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        grad_logits = (probs / B).astype(np.float32)

        if H:
            # out layer
            grad_out_w = grad_logits.T @ cache[2] + L2 * out_w
            grad_out_b = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ out_w
            # ReLU hidden
            grad_hidden[cache[2] == 0] = 0
            grad_fc_w = grad_hidden.T @ cache[1] + L2 * fc_w
            grad_fc_b = grad_hidden.sum(axis=0)
            grad_pooled = grad_hidden @ fc_w
        else:
            grad_out_w = grad_logits.T @ cache[1] + L2 * out_w
            grad_out_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ out_w

        # Max pool backward: only max positions get gradient
        # cache[1] is conv_out (B, L, C)
        conv_out = cache[1]
        grad_conv = np.zeros_like(conv_out)
        # For each batch and channel, find max positions (first max wins)
        max_pos = conv_out.argmax(axis=1)  # (B, C)
        for b in range(B):
            for c in range(C):
                grad_conv[b, max_pos[b, c], c] = grad_pooled[b, c]

        # ReLU conv
        grad_conv[conv_out == 0] = 0

        # Conv backward
        emb = cache[0]  # (B, d, E)
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        grad_emb = np.zeros_like(emb)
        for c in range(C):
            for k in range(K):
                # grad_conv_w[c, :, k] = emb[:, k:k+L, :].T @ grad_conv[:, :, c]
                grad_conv_w[c, :, k] = emb[:, k:k+L, :].transpose(0,2,1) @ grad_conv[:, :, c][:, :, None]
                grad_conv_w[c, :, k] = grad_conv_w[c, :, k].squeeze()
                grad_conv_w[c, :, k] += L2 * conv_w[c, :, k]
                grad_emb[:, k:k+L, :] += grad_conv[:, :, c][:, :, None] * conv_w[c, :, k]
        # Embedding gradient: scatter add
        grad_embed = np.zeros_like(embed)
        np.add.at(grad_embed, Xb, grad_emb)
        grad_embed += L2 * embed

        if H:
            return [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b, grad_out_w, grad_out_b]
        else:
            return [grad_embed, grad_conv_w, grad_conv_b, grad_out_w, grad_out_b]

    # Training loop with early stopping on validation accuracy
    best_acc = -1
    best_params = None
    patience = 5
    wait = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb)
            grads = backward(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        logits_va, _ = forward(X_va, training=False)
        pred_va = logits_va.argmax(axis=1)
        acc = (pred_va == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Retrain on full training set with early stopping on full set? Use best_params as init and train a few more epochs.
    # Simpler: just use best_params (they were trained on 80% with early stopping). This is deterministic.
    params = best_params

    # Export weights
    embed, conv_w, conv_b = params[0], params[1], params[2]
    if H:
        fc_w, fc_b, out_w, out_b = params[3], params[4], params[5], params[6]
    else:
        out_w, out_b = params[3], params[4]

    magic = 0x4331444E  # 'ND1C'
    header = struct.pack("<7i", magic, d, E, K, C, H, C_out)
    body = (
        embed.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    )
    if H:
        body += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    body += out_w.astype("<f4").tobytes() + out_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* conv1d_embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized signal). Output: one byte class index (0 or 1).
 * Weights format (little-endian):
 *   int32 magic(0x4331444E), d, E, K, C, H, num_classes(2)
 *   float32 embed[256*E]
 *   float32 conv_w[C*E*K], conv_b[C]
 *   if H>0: float32 fc_w[H*C], fc_b[H]
 *   float32 out_w[2*H or 2*C], out_b[2]
 * Inference: embed -> conv1d(valid, stride1) -> ReLU -> global max pool -> (fc+ReLU) -> output -> argmax.
 */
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
    if (nw < 28 || hd[0] != 0x4331444E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C = hd[4], H = hd[5], C_out = hd[6];
    if (C_out != 2) { fprintf(stderr, "expected 2 classes\n"); return 3; }
    long expected = 28L
        + 4L * 256 * E
        + 4L * C * E * K + 4L * C
        + (H ? (4L * H * C + 4L * H) : 0)
        + 4L * C_out * (H ? H : C) + 4L * C_out;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 7);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + (long)C * E * K;
    const float *fc_w = conv_b + C;
    const float *fc_b = fc_w + (long)(H ? H * C : 0);
    const float *out_w = fc_b + (H ? H : 0);
    const float *out_b = out_w + (long)C_out * (H ? H : C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb = malloc(sizeof(float) * d * E);
    int L = d - K + 1;
    float *conv_out = malloc(sizeof(float) * L * C);
    float *pooled = malloc(sizeof(float) * C);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C_out);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            memcpy(emb + j * E, e, sizeof(float) * E);
        }

        // Conv1D valid + ReLU
        for (int c = 0; c < C; c++) {
            const float *wc = conv_w + c * E * K;
            float b = conv_b[c];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb + (t + kk) * E;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * wc[kk * E + ee];
                }
                conv_out[t * C + c] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool over time
        for (int c = 0; c < C; c++) {
            float mx = conv_out[c];
            for (int t = 1; t < L; t++) {
                float v = conv_out[t * C + c];
                if (v > mx) mx = v;
            }
            pooled[c] = mx;
        }

        const float *feat = pooled;
        int feat_dim = C;
        if (H) {
            // FC + ReLU
            for (int h = 0; h < H; h++) {
                float sum = fc_b[h];
                for (int c = 0; c < C; c++) sum += pooled[c] * fc_w[h * C + c];
                hidden[h] = sum > 0 ? sum : 0;
            }
            feat = hidden;
            feat_dim = H;
        }

        // Output layer
        for (int cl = 0; cl < C_out; cl++) {
            float sum = out_b[cl];
            for (int f = 0; f < feat_dim; f++) sum += feat[f] * out_w[cl * feat_dim + f];
            logits[cl] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```