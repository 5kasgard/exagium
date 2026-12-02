/* Floor for minif2f_lean (queue P34): ./infer weights.bin in.rec N -- answers every statement with "sorry", which
   the checker scores 0 (sorryAx is not a standard axiom). */
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long N = atol(argv[3]);
    unsigned char rec[9] = {5, 0, 0, 0, 's', 'o', 'r', 'r', 'y'};
    for (long i = 0; i < N; i++) fwrite(rec, 1, 9, stdout);
    return 0;
}
