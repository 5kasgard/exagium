/* Tactic portfolio for minif2f_lean (queue P34): ./infer weights.bin in.rec N -- answers every statement with the same
   script, trying Lean and Mathlib's built-in decision procedures and simplifiers in turn. The Lean analogue of
   miniF2F's 'tidy' baseline (deterministic, no learning; 16.8% of valid in arXiv 2109.00110, with a different
   tactic list and Lean version). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *PROOF =
    "first | rfl | decide | (norm_num; done) | (simp; done) | omega | positivity | linarith | nlinarith"
    " | (field_simp; ring_nf; done)";   /* '; done': an alternative that leaves goals open fails, so first goes on */

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long N = atol(argv[3]);
    unsigned int n = (unsigned int)strlen(PROOF);
    unsigned char len[4] = {n & 255, (n >> 8) & 255, (n >> 16) & 255, (n >> 24) & 255};
    for (long i = 0; i < N; i++) { fwrite(len, 1, 4, stdout); fwrite(PROOF, 1, n, stdout); }
    return 0;
}
