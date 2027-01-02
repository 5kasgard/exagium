```hypothesis
Family: label-tinycnn. A tiny convolutional network (4 filters, 3x3, ReLU, then linear) exploits the 8x8 spatial structure of optdigits. It should surpass label-gbdt's 0.9791 accuracy because convolutions capture local stroke patterns better than tree splits on flattened pixels. Inference cost will be far lower than label-gbdt's 41k instructions (only ~3k multiply-adds). Failure: dev accuracy ≤ 0.9791 or instructions/item ≥ 41743.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
CONV_OUT = 4
KERNEL = 3
FC_HIDDEN = 256  # 4*8*8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad, stride):
    # x: (N, C, H, W)
    N, C, H, W = x.shape
    oh = (H + 2*pad - kh)//stride + 1
    ow = (W + 2*pad - kw)//stride + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    strides = x_pad.strides
    shape = (N, C, oh, ow, kh, kw)
    stride_shape = (strides[0], strides[1], strides[2]*stride, strides[3]*stride, strides[2], strides[3])
    cols = np.lib.stride_tricks.as_strided(x_pad, shape=shape, strides=stride_shape)
    return cols.transpose(0,2,3,1,4,5).reshape(N*oh*ow, C*kh*kw)

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # normalize to [0,1]
    X = X_bytes.astype(np.float32) / 16.0
    X = X.reshape(-1, 1, 8, 8)

    # parameters
    fan_in = KERNEL*KERNEL
    conv_W = (rng.uniform(-1,1,(CONV_OUT,1,KERNEL,KERNEL)) * math.sqrt(6.0/fan_in)).astype(np.float32)
    conv_b = np.zeros(CONV_OUT, np.float32)
    fc_W = (rng.uniform(-1,1,(C, FC_HIDDEN)) * math.sqrt(6.0/FC_HIDDEN)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            bsz = len(idx)

            # forward
            x_col = im2col(x, KERNEL, KERNEL, 1, 1)  # (bsz*64, 9)
            conv_out = x_col @ conv_W.reshape(CONV_OUT, -1).T + conv_b  # (bsz*64, 4)
            conv_out = conv_out.reshape(bsz, 8, 8, CONV_OUT).transpose(0,3,1,2)  # (bsz,4,8,8)
            relu_out = np.maximum(conv_out, 0)
            flat = relu_out.reshape(bsz, -1)  # (bsz, 256)
            logits = flat @ fc_W.T + fc_b
            probs = softmax(logits)
            probs[np.arange(bsz), yy] -= 1.0
            dlogits = probs / bsz

            # backward fc
            dfc_W = dlogits.T @ flat + L2 * fc_W
            dfc_b = dlogits.sum(0)
            dflat = dlogits @ fc_W

            # backward relu
            drelu = dflat.reshape(bsz, CONV_OUT, 8, 8)
            drelu[conv_out <= 0] = 0

            # backward conv
            dconv_out = drelu.transpose(0,2,3,1).reshape(-1, CONV_OUT)  # (bsz*64, 4)
            dconv_W = x_col.T @ dconv_out  # (9, 4)
            dconv_b = dconv_out.sum(0)
            dconv_W = dconv_W.T.reshape(CONV_OUT, 1, KERNEL, KERNEL) + L2 * conv_W

            grads = [dconv_W, dconv_b, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x544E4354  # "TCNT"
    out = struct.pack("<5i", magic, CONV_OUT, KERNEL, FC_HIDDEN, C)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x544E4354) { fprintf(stderr, "bad weights\n"); return 3; }
    int conv_out = hd[1], kernel = hd[2], fc_in = hd[3], C = hd[4];
    if (conv_out != 4 || kernel != 3 || fc_in != 256 || C != 10) { fprintf(stderr, "bad arch\n"); return 3; }
    long expected = 20 + 4L*(conv_out*1*kernel*kernel + conv_out + (long)C*fc_in + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += conv_out*1*kernel*kernel;
    const float *conv_b = p; p += conv_out;
    const float *fc_W = p; p += (long)C*fc_in;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(sizeof(float)*conv_out*8*8);
    float *fc_buf = malloc(sizeof(float)*C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // input to float[1][8][8]
        float in[8][8];
        for (int y=0;y<8;y++) for (int x_=0;x_<8;x_++) in[y][x_] = xi[y*8+x_] / 16.0f;

        // conv + ReLU
        for (int oc=0; oc<conv_out; oc++) {
            for (int oy=0; oy<8; oy++) {
                for (int ox=0; ox<8; ox++) {
                    float sum = conv_b[oc];
                    for (int ky=0; ky<3; ky++) {
                        int iy = oy + ky - 1;
                        for (int kx=0; kx<3; kx++) {
                            int ix = ox + kx - 1;
                            if (iy>=0 && iy<8 && ix>=0 && ix<8) {
                                sum += in[iy][ix] * conv_W[((oc*1+0)*3+ky)*3+kx];
                            }
                        }
                    }
                    conv_buf[(oc*8+oy)*8+ox] = sum > 0 ? sum : 0;
                }
            }
        }

        // fc
        for (int c=0; c<C; c++) {
            float sum = fc_b[c];
            for (int j=0; j<fc_in; j++) sum += conv_buf[j] * fc_W[(long)c*fc_in + j];
            fc_buf[c] = sum;
        }

        unsigned char best = 0;
        for (int c=1; c<C; c++) if (fc_buf[c] > fc_buf[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```