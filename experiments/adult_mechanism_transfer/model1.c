#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.3cb6cd6c49380p-2,0x1.0f9af4d7835fdp-2,0x1.4ebdfa720537bp-1,0x1.09dc1d4de3b60p+0};
s+=l0[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l1[]={-0x1.129a098469d79p-2,0x1.48c3f4f16d9a6p-3,0x1.bdbd601b4e1dep-2,0x1.18e755c83a496p-1};
s+=l1[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l2[]={-0x1.e0f468b65bb22p-3,0x1.1caab3d45c51dp-4,-0x1.6b5f0bd363da7p-5,0x1.9646317176973p-2};
s+=l2[((x[5]==2)<<0)|((x[3]==9)<<1)];
static const double l3[]={-0x1.a25ac682d45c6p-3,0x1.03a053e6958ccp-4,0x1.7b414106554bep-2,0x1.935e1b2ae78b0p-2};
s+=l3[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l4[]={-0x1.6c6c1d3d8379ap-3,0x1.5232a19fba251p-5,0x1.2d805421fc332p-2,0x1.2607da2d6ad59p-2};
s+=l4[((x[5]==2)<<0)|((x[10]>7)<<1)];
static const double l5[]={-0x1.0b016ce2f1240p-4,0x1.41ac5c3f0ca87p-3,0x1.3551b86a7eb79p-2,0x1.e7c960e6bc1afp-3};
s+=l5[((x[3]==9)<<0)|((x[10]>11)<<1)];
static const double l6[]={-0x1.1eeadaaa68e92p-3,0x1.2a9c51d004c18p-5,0x1.86abf6d4272f5p-3,0x1.1a39ee7a426b5p-2};
s+=l6[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l7[]={-0x1.02ba5aa6a1ca2p-3,0x1.07c2ae5bb7673p-5,0x1.8008e39c9ba1ap-8,0x1.463f0906c545bp-3};
s+=l7[((x[3]==9)<<0)|((x[5]==2)<<1)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
