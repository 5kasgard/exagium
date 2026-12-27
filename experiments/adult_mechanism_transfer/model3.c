#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.5e06ef5607aeap-2,0x1.324ffd9c148f6p-3,-0x1.29a33d812d87ep-4,0x1.919169b0c4d22p-1};
s+=l0[((x[5]==2)<<0)|((x[4]>11)<<1)];
static const double l1[]={-0x1.4516392a7d67bp-2,-0x1.30656d9b61902p-9,-0x1.7b98a728b2af1p-3,0x1.536f96d3e8637p-2};
s+=l1[((x[5]==2)<<0)|((x[4]>8)<<1)];
static const double l2[]={-0x1.19feff50abec0p-2,0x1.b60279e5537b5p-5,-0x1.d9e24f7da880dp-11,0x1.169b10ab608a4p-2};
s+=l2[((x[5]==2)<<0)|((x[4]>11)<<1)];
static const double l3[]={-0x1.b6ca12044a94bp-3,0x1.ed34bfecf88a1p-5,0x1.116d832b70534p-2,0x1.24d0a47b24be7p-2};
s+=l3[((x[5]==2)<<0)|((x[4]>12)<<1)];
static const double l4[]={-0x1.d90b367b074e9p-3,0x1.1b8111d538f7ap-9,-0x1.a4082f6e30e2ep-8,0x1.3488b57c6f42cp-3};
s+=l4[((x[5]==2)<<0)|((x[4]>9)<<1)];
static const double l5[]={-0x1.00d4977a8e1f6p-2,-0x1.a60622a7cdac8p-4,-0x1.de4e0582bd17dp-3,0x1.3a9d8096e9544p-4};
s+=l5[((x[4]>7)<<0)|((x[5]==2)<<1)];
static const double l6[]={-0x1.55f6d6b3c8ddbp-7,-0x1.0fda90c507255p-2,0x1.68ec35d07a676p-3,-0x1.afc1a0302b6b0p-3};
s+=l6[((x[6]==8)<<0)|((x[4]>12)<<1)];
static const double l7[]={-0x1.c5802ec07a1c7p-3,-0x1.3e913817aa791p-4,-0x1.6fd8abdbfb437p-3,0x1.b5ecc831ec65cp-5};
s+=l7[((x[4]>7)<<0)|((x[5]==2)<<1)];
static const double l8[]={-0x1.b43b445ff60acp-9,0x1.030ef223de31cp-2,-0x1.d554e90627d1fp-3,0x1.683c09d4b514cp-4};
s+=l8[((x[1]==5)<<0)|((x[6]==8)<<1)];
static const double l9[]={-0x1.679b4c3d9643dp-4,0x1.ab361f16849acp-2,0x1.fc374c608a48ep-7,0x1.2fae76f1a1d09p-3};
s+=l9[((x[4]>13)<<0)|((x[5]==2)<<1)];
static const double l10[]={-0x1.399502532646fp-3,0x1.432be881e9bf5p-6,-0x1.d6929d536f3d4p-3,-0x1.63524f539e378p-3};
s+=l10[((x[4]>6)<<0)|((x[6]==8)<<1)];
static const double l11[]={-0x1.221eb0e08a6e8p-3,0x1.a8baaf3ed8108p-5,-0x1.272621102a1ccp-8,0x1.7cc4667e1863fp-5};
s+=l11[((x[4]>9)<<0)|((x[5]==2)<<1)];
static const double l12[]={-0x1.89ef191d33313p-3,0x1.8946fd6a40d3ep-4,-0x1.0b1beaa0117e0p-8,0x1.547b8f31375a0p-3};
s+=l12[((x[1]==5)<<0)|((x[4]>4)<<1)];
static const double l13[]={-0x1.75a3f03d8990dp-4,-0x1.d9b622943b2fep-4,0x1.eaf77552d7d3ap-7,-0x1.2fb71a7c2cfd2p-3};
s+=l13[((x[6]==8)<<0)|((x[13]==39)<<1)];
static const double l14[]={-0x1.036eaea0f22abp-8,0x1.2004b2f73282ap-3,-0x1.ed143f5630020p-3,-0x1.c169e194b0e57p-10};
s+=l14[((x[4]>13)<<0)|((x[7]==2)<<1)];
static const double l15[]={-0x1.7647f416a2adap-5,0x1.0aa568fb62846p-6,0x1.296139a70e5dap-3,0x1.97d9fb37b2d17p-4};
s+=l15[((x[4]>8)<<0)|((x[1]==5)<<1)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
