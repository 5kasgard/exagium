#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.698c0a06ab572p-2,0x1.9ed34a4557dd2p-4,-0x1.1f34ebd2aa59bp-3,0x1.64d9957f9a780p-1,0x1.3a0b2e9c5039cp-1,0x1.0ec8099417929p+0,0x1.b63ecfbfa683ap-1,0x1.20043f9e85e0cp+0};
s+=l0[((x[5]==2)<<0)|((x[4]>11)<<1)|((x[10]>11)<<2)];
static const double l1[]={-0x1.4ef5119dcb209p-2,-0x1.7edbd332b9b0bp-6,0x1.1e9825f915e9bp-2,0x1.eebf57ca05635p-2,-0x1.c4e6197b788b0p-3,0x1.2fe4f1d955cecp-2,0x1.0ee1395784a22p-1,0x1.25db776e071e7p-1};
s+=l1[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[4]>8)<<2)];
static const double l2[]={-0x1.4bc17322da8b0p-2,-0x1.63cfef787376bp-3,-0x1.ee6a619b115d9p-3,0x1.7cd7dd1b6b7d4p-5,-0x1.cb9a1f073e17bp-3,0x1.ac60bd2a598f5p-4,0x1.1a516f8f596e4p-3,0x1.3904bb3105169p-2};
s+=l2[((x[5]==2)<<0)|((x[4]>11)<<1)|((x[0]>14)<<2)];
static const double l3[]={-0x1.ba39f8b22df31p-3,0x1.381ef0660cef5p-5,0x1.9f02f4c04a72cp-2,0x1.a96ba3b97acc3p-2,0x1.1187c87178b37p-2,0x1.0549542a76bebp-1,-0x0.0p+0,-0x0.0p+0};
s+=l3[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[11]>5)<<2)];
static const double l4[]={-0x1.2b0a42dffd2ddp-2,-0x1.d0dcce714ea73p-5,-0x1.11f53eaf964ddp-3,0x1.4cb486f8820d7p-3,0x1.f53f8a8643021p-5,0x1.28561c32aa505p-2,0x1.3a153dde932c2p-4,0x1.60b2cb142f7f4p-2};
s+=l4[((x[0]>12)<<0)|((x[12]>21)<<1)|((x[10]>7)<<2)];
static const double l5[]={-0x1.292c3fa3fff56p-2,-0x1.d0e0f9467ea18p-3,-0x1.af7b231db008bp-3,-0x1.cceb47c158471p-4,-0x1.76c2238d6b386p-3,0x1.7c12f7fdeb503p-7,-0x1.87c30c0706eb3p-6,0x1.8175bd3da4709p-3};
s+=l5[((x[0]>17)<<0)|((x[4]>9)<<1)|((x[12]>15)<<2)];
static const double l6[]={-0x1.aa2bca47e5d1fp-3,-0x1.0ef6a0a217c57p-6,0x1.3928d23d4d0eep-4,0x1.dc5657206a07dp-3,0x1.61f4b7c90ee2bp-6,0x1.71893181e5d13p-3,-0x0.0p+0,-0x0.0p+0};
s+=l6[((x[5]==2)<<0)|((x[6]==4)<<1)|((x[6]==10)<<2)];
static const double l7[]={-0x1.ec4f9b9cbe700p-3,-0x1.c0941c5cf418cp-3,-0x1.e24b6dc53d7bep-3,0x1.e1a0225aebf24p-6,0x1.c417737960707p-6,0x1.3429f06f26800p-4,0x1.f19ad9670952dp-4,0x1.4c1b29afcd2efp-2};
s+=l7[((x[0]>10)<<0)|((x[4]>7)<<1)|((x[10]>11)<<2)];
static const double l8[]={-0x1.89f9085fed0a2p-3,0x1.8a7f1b390e166p-3,0x1.36c489045ce73p-3,-0x0.0p+0,-0x1.e9b16623be3a9p-8,0x1.55c40ce5a437dp-2,0x1.25066a84e2cc7p-2,-0x0.0p+0};
s+=l8[((x[11]>5)<<0)|((x[10]>11)<<1)|((x[12]>17)<<2)];
static const double l9[]={-0x1.cb3e0e5abe4f0p-3,-0x1.92a4735661508p-3,-0x1.10f49bf89b057p-7,-0x1.b188aae9b0c03p-4,-0x1.612074af626ccp-3,0x1.588dc24fb266ap-5,0x1.5d8e3a0aaff7fp-4,0x1.71a7aedd9ab70p-4};
s+=l9[((x[5]==2)<<0)|((x[12]>24)<<1)|((x[4]>6)<<2)];
static const double l10[]={-0x1.65de42535d575p-4,0x1.5a4fb19be6e48p-5,-0x1.b8ad454045bbcp-3,-0x1.b4f4e879529acp-3,0x1.d3a3a8da0dd4bp-4,0x1.199c5f5df9502p-2,0x1.7ea9dfdbb5a3fp-6,0x1.53a0593d62b92p-6};
s+=l10[((x[0]>19)<<0)|((x[6]==8)<<1)|((x[11]>5)<<2)];
static const double l11[]={-0x1.8db3d83c70362p-6,-0x1.dc084b3a357d4p-3,0x1.008707b99fb9cp-2,0x1.0748b8c4dbf35p-6,0x1.e4e3af4e8b327p-4,-0x1.5a827786bd8f8p-3,0x1.be002ea2c67ebp-3,-0x1.6a86de287ea3ap-8};
s+=l11[((x[7]==3)<<0)|((x[10]>11)<<1)|((x[6]==4)<<2)];
static const double l12[]={-0x1.cba711a406e2dp-6,0x1.31f15e1a29280p-2,0x1.79ebee2c21f2bp-10,0x1.c44cea02b11d4p-4,-0x1.84d1edde763b8p-3,0x1.135d501daf4edp-4,0x1.9e9de3e02edf4p-4,0x1.00a4e94b1ac86p-3};
s+=l12[((x[4]>12)<<0)|((x[5]==2)<<1)|((x[9]==0)<<2)];
static const double l13[]={-0x1.d4ed68b55c2bbp-3,0x1.6565fe7cedc16p-7,-0x1.ed3946f7b772fp-5,-0x1.e1bcf9dfad97ep-3,0x1.e3a40b8002707p-5,0x1.dc6db3e97f676p-3,-0x0.0p+0,0x1.2516e0be06146p-8};
s+=l13[((x[0]>8)<<0)|((x[6]==5)<<1)|((x[10]>11)<<2)];
static const double l14[]={-0x1.966fb0eac45b6p-3,0x1.b1822a8f704e8p-6,-0x0.0p+0,0x1.b3eee73d6be43p-7,-0x1.79df4e3bfb98cp-3,-0x1.f3de86005f973p-4,0x1.5bb909062f777p-4,0x1.8280d6d002f24p-4};
s+=l14[((x[12]>15)<<0)|((x[7]==5)<<1)|((x[9]==0)<<2)];
static const double l15[]={-0x1.79e699c8a54f5p-3,-0x1.888a39c66407ap-5,-0x1.fea744378d4e4p-4,0x1.f365750867377p-5,-0x1.88c457c515696p-5,-0x1.356b8638d26cdp-6,-0x1.af7059d61dc60p-5,-0x1.783854d0d5259p-4};
s+=l15[((x[4]>7)<<0)|((x[0]>20)<<1)|((x[1]==6)<<2)];
static const double l16[]={-0x1.1a09486e256a0p-7,0x1.65d88a65612e0p-3,-0x1.70dcfbe003653p-3,0x1.54dbb9e13736dp-7,0x1.5efc0eef30478p-3,0x1.9a48e3fdb9a93p-3,0x1.7fc7edf077495p-5,-0x0.0p+0};
s+=l16[((x[4]>13)<<0)|((x[6]==8)<<1)|((x[11]>5)<<2)];
static const double l17[]={-0x1.53113b4d2f897p-5,-0x0.0p+0,-0x1.550902f0d2152p-3,-0x1.9b26057fdbe9ep-6,-0x1.d2ed2af55b9a8p-3,0x1.d3ed5917e3ff7p-5,0x1.8343172e2c4efp-8,0x1.a0b2e6b1f6797p-3};
s+=l17[((x[10]>11)<<0)|((x[0]>7)<<1)|((x[4]>4)<<2)];
static const double l18[]={-0x1.b03adb24a8d23p-4,0x1.3c1e381aa5eebp-4,-0x1.2771a35db4a53p-4,-0x1.4ad13ed429504p-4,0x1.dc9b897695cfep-11,0x1.8839cc3c22bb5p-5,-0x1.4701f2b03adb4p-3,-0x1.4249d672f506dp-3};
s+=l18[((x[12]>21)<<0)|((x[6]==5)<<1)|((x[5]==2)<<2)];
static const double l19[]={-0x1.6febf634c690ap-5,0x1.65559ee542bdfp-3,0x1.1bb59bfba7df7p-4,-0x0.0p+0,0x1.f672b2f48e734p-5,-0x0.0p+0,-0x0.0p+0,-0x0.0p+0};
s+=l19[((x[6]==13)<<0)|((x[6]==4)<<1)|((x[6]==10)<<2)];
static const double l20[]={-0x1.2bafbc8da17f5p-6,-0x1.8001a87b758bbp-3,-0x0.0p+0,-0x0.0p+0,0x1.e5b75daa5d7f9p-5,0x1.0f435f19daf3bp-6,-0x1.e3faf4a7e6b04p-4,-0x1.c9400454e4320p-7};
s+=l20[((x[7]==3)<<0)|((x[0]>46)<<1)|((x[0]>27)<<2)];
static const double l21[]={-0x1.704624b0b47e3p-6,0x1.4a7bbceffb09bp-3,0x1.083702581c1a9p-3,-0x0.0p+0,0x1.35b7cf4835545p-3,-0x1.323c39f79e198p-5,0x1.4b315a0a86357p-5,-0x0.0p+0};
s+=l21[((x[11]>5)<<0)|((x[10]>7)<<1)|((x[1]==1)<<2)];
static const double l22[]={-0x1.270afd98803c7p-3,0x1.12f52f173853dp-6,-0x0.0p+0,0x1.b5ce8cf5fe1cbp-7,-0x1.0d486beccd7afp-3,-0x1.7edd68a28fe14p-4,0x1.2dd09062530bap-4,0x1.200239401937fp-4};
s+=l22[((x[12]>15)<<0)|((x[7]==5)<<1)|((x[9]==0)<<2)];
static const double l23[]={0x1.1c17c8f184be7p-10,-0x1.df4e699685a24p-4,-0x1.53c5d2aa361a4p-5,-0x1.06a9866871ceep-6,-0x1.1a7a6a8c00af0p-5,-0x1.2665d9dfd56e0p-4,-0x1.b1b31b09c7339p-5,0x1.f10c5488a4fcdp-5};
s+=l23[((x[2]>64)<<0)|((x[13]==39)<<1)|((x[4]>8)<<2)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
