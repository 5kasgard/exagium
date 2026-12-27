#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.594dd4021f91ap-2,0x1.2ccc986cd26c9p-3,-0x1.1aad79c58b044p-4,0x1.80fb1809c4a1bp-1};
s+=l0[((x[5]==2)<<0)|((x[4]>11)<<1)];
static const double l1[]={-0x1.3c984e6ba95c7p-2,-0x1.8390c3256eeb4p-10,-0x1.748ef45237414p-3,0x1.547f182cff2e3p-2};
s+=l1[((x[5]==2)<<0)|((x[4]>8)<<1)];
static const double l2[]={-0x1.15ad05349091ep-2,0x1.b39e5d413e0a5p-5,-0x1.743711fc23805p-9,0x1.17a98514d7bf5p-2};
s+=l2[((x[5]==2)<<0)|((x[4]>11)<<1)];
static const double l3[]={-0x1.f3db39d29a717p-3,0x1.918ebd51b2154p-6,0x1.29f75ab418a53p-4,0x1.947e48fcbe8c7p-3};
s+=l3[((x[5]==2)<<0)|((x[12]>24)<<1)];
static const double l4[]={-0x1.7ea5e19d120c4p-3,0x1.2315acba05af7p-5,0x1.03f9610e18afep-2,0x1.f2c2a3fc7b991p-3};
s+=l4[((x[5]==2)<<0)|((x[4]>12)<<1)];
static const double l5[]={-0x1.e16e0c4509df5p-3,-0x1.43deca3e1b161p-5,-0x1.b9d2ae0981cdbp-4,0x1.1278e74d3357ap-3};
s+=l5[((x[12]>17)<<0)|((x[4]>9)<<1)];
static const double l6[]={-0x1.d780c09665380p-3,0x1.21d837530a725p-4,0x1.eed3cb542f355p-10,0x1.9055e5473326dp-2};
s+=l6[((x[11]>5)<<0)|((x[4]>7)<<1)];
static const double l7[]={-0x1.7ee406f8d9b6cp-3,0x1.028a2e713a24fp-4,0x1.c359dbdfa91dbp-8,0x1.b1b5fd7f2aa49p-4};
s+=l7[((x[12]>21)<<0)|((x[5]==2)<<1)];
static const double l8[]={-0x1.9c994036fa0f6p-3,0x1.67d3c3e1d4be7p-8,0x1.06771c01a49bep-4,0x1.2b9a7d31a8bafp-2};
s+=l8[((x[12]>15)<<0)|((x[11]>5)<<1)];
static const double l9[]={-0x1.495b42ec0289bp-3,-0x1.3336dd58827f4p-4,-0x1.5dc18fdc25ef5p-3,0x1.cda5806ddafa2p-5};
s+=l9[((x[4]>7)<<0)|((x[5]==2)<<1)];
static const double l10[]={-0x1.5740251b76c4cp-3,-0x1.d5bb23d1f6812p-7,-0x1.0ab46fd12eeb9p-7,0x1.584717f74499ep-3};
s+=l10[((x[4]>12)<<0)|((x[12]>15)<<1)];
static const double l11[]={-0x1.51668083baf87p-3,0x1.e469fbd0fceb2p-5,0x1.108f0111bc6d8p-10,0x1.c842080d1c21fp-3};
s+=l11[((x[11]>5)<<0)|((x[4]>6)<<1)];
static const double l12[]={-0x1.132f699425010p-3,0x1.ca7f6398060b9p-5,0x1.2bc168f8bb6fdp-8,0x1.b7c0a7c5e4b1fp-5};
s+=l12[((x[12]>21)<<0)|((x[5]==2)<<1)];
static const double l13[]={-0x1.0c55bc7c8a8adp-3,0x1.c663eb6b191e0p-5,-0x1.d23a7f21a9053p-10,0x1.bc0e6af8af5d1p-5};
s+=l13[((x[4]>10)<<0)|((x[5]==2)<<1)];
static const double l14[]={-0x1.fe15f3d0660b7p-4,0x1.655b0768248d7p-6,0x1.6fb89ad06c7cbp-11,0x1.7560d93ef7dffp-3};
s+=l14[((x[4]>13)<<0)|((x[12]>15)<<1)];
static const double l15[]={-0x1.09b987d9aeb81p-6,0x1.7cf2523015ca6p-3,0x1.3ec400ae91d23p-3,-0x1.0f206495e03cep-8};
s+=l15[((x[11]>5)<<0)|((x[1]==1)<<1)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
