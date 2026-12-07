```hypothesis
Family: label-smallcnn. A tiny CNN (8 3x3 filters, ReLU, global average pooling, linear) exploits spatial locality in 8x8 digit images. With only 298 parameters it should beat label-linear (0.9613) on accuracy while keeping inference cost low (~3k FLOPs/item). Failure if dev accuracy ≤ 0.9613 or instructions/item ≥ 5058.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    def normalize(X, mean, std):
        return (X.astype(np.float32) - mean) / std

    best_acc, best_lr = -1, 1e-3
    for lr in [1e-3, 3e-3]:
        rng = np.random.default_rng(SEED)
        mean = X_tr.mean(axis=0).astype(np.float32)
        std = X_tr.std(axis=0).astype(np.float32); std[std==0]=1.0
        X_tr_n = normalize(X_tr, mean, std)
        X_va_n = normalize(X_va, mean, std)

        Wc = rng.normal(0, np.sqrt(2.0/9), (8,3,3)).astype(np.float32)
        bc = np.zeros(8, np.float32)
        Wf = rng.normal(0, np.sqrt(2.0/8), (8,10)).astype(np.float32)
        bf = np.zeros(10, np.float32)
        params = [Wc, bc, Wf, bf]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t, beta1, beta2, eps, L2 = 0, 0.9, 0.999, 1e-8, 1e-4
        batch, epochs = 64, 10

        for _ in range(epochs):
            perm = rng.permutation(len(X_tr_n))
            for i in range(0, len(X_tr_n), batch):
                idx = perm[i:i+batch]
                x = X_tr_n[idx].reshape(-1,8,8)
                yb = y_tr[idx]
                B = x.shape[0]
                # forward
                conv = np.zeros((B,6,6,8), np.float32)
                for f in range(8):
                    for i_h in range(6):
                        for j_w in range(6):
                            patch = x[:, i_h:i_h+3, j_w:j_w+3]
                            conv[:,i_h,j_w,f] = np.sum(patch * Wc[f], axis=(1,2)) + bc[f]
                relu = np.maximum(conv, 0)
                gap = relu.mean(axis=(1,2))
                logits = gap @ Wf + bf
                # loss grad
                logits -= logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                probs = exp / exp.sum(axis=1, keepdims=True)
                grad = probs; grad[np.arange(B), yb] -= 1; grad /= B
                # backprop
                gWf = gap.T @ grad + L2 * Wf
                gbf = grad.sum(axis=0)
                ggap = grad @ Wf.T
                grelu = ggap[:,None,None,:].repeat(6,1).repeat(6,2)
                grelu[conv <= 0] = 0
                gWc = np.zeros_like(Wc); gbc = np.zeros_like(bc)
                for f in range(8):
                    for i_h in range(6):
                        for j_w in range(6):
                            patch = x[:, i_h:i_h+3, j_w:j_w+3]
                            g = grelu[:,i_h,j_w,f][:,None,None]
                            gWc[f] += np.sum(patch * g, axis=0)
                            gbc[f] += np.sum(g)
                gWc += L2 * Wc
                grads = [gWc, gbc, gWf, gbf]
                t += 1
                for k, (p, gr) in enumerate(zip(params, grads)):
                    m[k] = beta1*m[k] + (1-beta1)*gr
                    v[k] = beta2*v[k] + (1-beta2)*gr*gr
                    mh = m[k] / (1 - beta1**t)
                    vh = v[k] / (1 - beta2**t)
                    p -= lr * mh / (np.sqrt(vh) + eps)

        # eval
        B = len(X_va_n)
        x = X_va_n.reshape(B,8,8)
        conv = np.zeros((B,6,6,8), np.float32)
        for f in range(8):
            for i_h in range(6):
                for j_w in range(6):
                    patch = x[:, i_h:i_h+3, j_w:j_w+3]
                    conv[:,i_h,j_w,f] = np.sum(patch * Wc[f], axis=(1,2)) + bc[f]
        relu = np.maximum(conv, 0)
        gap = relu.mean(axis=(1,2))
        logits = gap @ Wf + bf
        acc = (logits.argmax(axis=1) == y_va).mean()
        if acc > best_acc:
            best_acc, best_lr = acc, lr

    # final training on all data
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32); std[std==0]=1.0
    X_n = normalize(X, mean, std)
    rng = np.random.default_rng(SEED)
    Wc = rng.normal(0, np.sqrt(2.0/9), (8,3,3)).astype(np.float32)
    bc = np.zeros(8, np.float32)
    Wf = rng.normal(0, np.sqrt(2.0/8), (8,10)).astype(np.float32)
    bf = np.zeros(10, np.float32)
    params = [Wc, bc, Wf, bf]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t, beta1, beta2, eps, L2 = 0, 0.9, 0.999, 1e-8, 1e-4
    batch = 64
    max_epochs = min(50, math.ceil(600000 / n))

    for _ in range(max_epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i+batch]
            x = X_n[idx].reshape(-1,8,8)
            yb = y[idx]
            B = x.shape[0]
            conv = np.zeros((B,6,6,8), np.float32)
            for f in range(8):
                for i_h in range(6):
                    for j_w in range(6):
                        patch = x[:, i_h:i_h+3, j_w:j_w+3]
                        conv[:,i_h,j_w,f] = np.sum(patch * Wc[f], axis=(1,2)) + bc[f]
            relu = np.maximum(conv, 0)
            gap = relu.mean(axis=(1,2))
            logits = gap @ Wf + bf
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grad = probs; grad[np.arange(B), yb] -= 1; grad /= B
            gWf = gap.T @ grad + L2 * Wf
            gbf = grad.sum(axis=0)
            ggap = grad @ Wf.T
            grelu = ggap[:,None,None,:].repeat(6,1).repeat(6,2)
            grelu[conv <= 0] = 0
            gWc = np.zeros_like(Wc); gbc = np.zeros_like(bc)
            for f in range(8):
                for i_h in range(6):
                    for j_w in range(6):
                        patch = x[:, i_h:i_h+3, j_w:j_w+3]
                        g = grelu[:,i_h,j_w,f][:,None,None]
                        gWc[f] += np.sum(patch * g, axis=0)
                        gbc[f] += np.sum(g)
            gWc += L2 * Wc
            grads = [gWc, gbc, gWf, gbf]
            t += 1
            for k, (p, gr) in enumerate(zip(params, grads)):
                m[k] = beta1*m[k] + (1-beta1)*gr
                v[k] = beta2*v[k] + (1-beta2)*gr*gr
                mh = m[k] / (1 - beta1**t)
                vh = v[k] / (1 - beta2**t)
                p -= best_lr * mh / (np.sqrt(vh) + eps)

    out = struct.pack("<4i", 0x434E4E31, d, 8, C)
    out += mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + (64+64+8*3*3+8+8*10+10)*4L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + 64;
    const float *Wc   = std + 64;                    // [8][3][3]
    const float *bc   = Wc + 8*3*3;
    const float *Wf   = bc + 8;                      // [8][10]
    const float *bf   = Wf + 8*10;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float img[8][8];
    float conv[6][6][8];
    float gap[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int p = 0; p < 64; p++) {
            img[p/8][p%8] = (xi[p] - mean[p]) / std[p];
        }
        // convolution
        for (int f = 0; f < 8; f++) {
            for (int i_h = 0; i_h < 6; i_h++) {
                for (int j_w = 0; j_w < 6; j_w++) {
                    float sum = bc[f];
                    for (int di = 0; di < 3; di++) {
                        for (int dj = 0; dj < 3; dj++) {
                            sum += img[i_h+di][j_w+dj] * Wc[(f*3+di)*3+dj];
                        }
                    }
                    conv[i_h][j_w][f] = sum;
                }
            }
        }
        // ReLU + global average pooling
        for (int f = 0; f < 8; f++) {
            float sum = 0.0f;
            for (int i_h = 0; i_h < 6; i_h++)
                for (int j_w = 0; j_w < 6; j_w++)
                    sum += fmaxf(conv[i_h][j_w][f], 0.0f);
            gap[f] = sum / 36.0f;
        }
        // linear
        for (int c = 0; c < 10; c++) {
            float sum = bf[c];
            for (int f = 0; f < 8; f++)
                sum += gap[f] * Wf[f*10 + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```