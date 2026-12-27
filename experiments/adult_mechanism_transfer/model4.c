#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.698c0a06ab572p-3,0x1.9ed34a4557dd2p-5,-0x1.1f34ebd2aa59bp-4,0x1.64d9957f9a780p-2,0x1.3a0b2e9c5039cp-2,0x1.0ec8099417929p-1,0x1.b63ecfbfa683ap-2,0x1.20043f9e85e0cp-1};
s+=l0[((x[5]==2)<<0)|((x[4]>11)<<1)|((x[10]>11)<<2)];
static const double l1[]={-0x1.56be426eb88e4p-3,0x1.28e40ccb9b8a4p-5,0x1.d986c51fabd7ep-3,0x1.7921781bb6ba6p-2,-0x1.321dda66d10cap-4,0x1.f1df1e375263fp-3,0x1.55be1224474f1p-2,0x1.8ce168043a24ep-2};
s+=l1[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[4]>10)<<2)];
static const double l2[]={-0x1.4fcf669fb47c9p-3,-0x1.3b3c77096a074p-7,0x1.2fcce8d310b82p-3,0x1.0e2290820edeep-2,-0x1.c7e96b23bafcep-4,0x1.444d3019c23e5p-3,0x1.1d7476f80ed54p-2,0x1.41ec7fdd32abfp-2};
s+=l2[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[4]>8)<<2)];
static const double l3[]={-0x1.36aa7326f7828p-3,0x1.a1e2b465dc715p-6,-0x1.4a4140542667ep-5,0x1.55602790d0f50p-3,0x1.6eef907725d29p-3,0x1.04d6459f2f8bcp-2,0x1.cdbc1ca4021bdp-3,0x1.0bdbf964d17f3p-2};
s+=l3[((x[5]==2)<<0)|((x[4]>11)<<1)|((x[10]>11)<<2)];
static const double l4[]={-0x1.2817b056ff4cap-3,0x1.5f245c44f1df6p-6,0x1.3fba598142e12p-3,0x1.cc3efd6f61b2ep-3,-0x1.2158e5382d446p-5,0x1.1a9f1be0e07a4p-3,0x1.96766179ab9c6p-3,0x1.dbb77b2c61928p-3};
s+=l4[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[4]>11)<<2)];
static const double l5[]={-0x1.d64240385b94bp-4,0x1.235b0b997ec8ap-5,0x1.732eab47f90afp-3,0x1.bdd6b85d437cap-3,0x1.fe5b8551b6778p-4,0x1.20845fd4e38bcp-2,-0x0.0p+0,-0x0.0p+0};
s+=l5[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[11]>5)<<2)];
static const double l6[]={-0x1.16fbff29c66b3p-3,0x1.776d11918a415p-14,-0x1.41ca253e07b36p-5,0x1.a0992a59b8bdfp-4,0x1.5158332816a46p-4,0x1.4578f67bbdff6p-3,0x1.5c8134c6d2ce4p-3,0x1.682ea953dd7fdp-3};
s+=l6[((x[5]==2)<<0)|((x[4]>9)<<1)|((x[10]>7)<<2)];
static const double l7[]={-0x1.148bb2778a97cp-3,-0x1.c0c9d9f7fbfecp-4,-0x0.0p+0,-0x0.0p+0,-0x1.8cce454d08ca3p-4,0x1.a60881039b27ep-5,0x1.e4206b394d67ep-4,0x1.273ca0fcc5ec3p-3};
s+=l7[((x[5]==2)<<0)|((x[4]>12)<<1)|((x[4]>7)<<2)];
static const double l8[]={-0x1.f17b69a8d3e71p-4,0x1.39e463a8f7f05p-8,-0x1.a0a46353a56f5p-8,0x1.468f61d7cd94ap-4,0x1.e44d24646b2c6p-4,0x1.5e342ef4350b3p-3,0x1.2bee428cc383ap-3,0x1.6e0147be6165bp-3};
s+=l8[((x[5]==2)<<0)|((x[4]>11)<<1)|((x[10]>11)<<2)];
static const double l9[]={-0x1.647502b06dc60p-4,0x1.a35e5fbf84ebcp-7,0x1.1c3868cc48fe4p-3,0x1.672a456a002c6p-3,0x1.222adb52a4432p-3,0x1.b064973c3be6ep-3,-0x0.0p+0,-0x0.0p+0};
s+=l9[((x[5]==2)<<0)|((x[10]>11)<<1)|((x[11]>5)<<2)];
static const double l10[]={-0x1.ca98a96b6b151p-4,-0x1.1e5c5636f5f9bp-10,0x1.9b0f3f11a2540p-9,0x1.0e84f5316c9a0p-4,0x1.63aa2a77dbbe8p-4,0x1.ef1b5c3dba6d7p-4,0x1.0d11c86a4e6e8p-3,0x1.0f3923bbbdf9ap-3};
s+=l10[((x[5]==2)<<0)|((x[4]>11)<<1)|((x[10]>7)<<2)];
static const double l11[]={-0x1.d92b2b3ba52a8p-4,-0x1.b5ce7fd8a91f1p-6,-0x1.3d143da52ba38p-5,0x1.974e481a85a7dp-5,0x1.ba79cc757d065p-5,0x1.ef35bebbb3290p-4,0x1.f712c74593320p-4,0x1.46a259481588ep-3};
s+=l11[((x[5]==2)<<0)|((x[4]>8)<<1)|((x[10]>11)<<2)];
static const double l12[]={-0x1.d7b61b95bf45cp-4,0x1.f7bbb24b8b11ep-5,0x1.a917fb7d2ad10p-6,-0x0.0p+0,-0x1.3864dd6887f5ep-8,0x1.7a41282ba2e36p-3,0x1.30ba104c7c4cep-3,-0x0.0p+0};
s+=l12[((x[11]>5)<<0)|((x[10]>11)<<1)|((x[4]>7)<<2)];
static const double l13[]={-0x1.b5606217b93bdp-4,-0x0.0p+0,-0x1.71b7efa06a07dp-4,-0x0.0p+0,-0x1.16068408b95e4p-4,0x1.bb3017a9697cdp-4,0x1.a8a580cac7d06p-6,0x1.71c10f548d03dp-4};
s+=l13[((x[4]>12)<<0)|((x[5]==2)<<1)|((x[4]>7)<<2)];
static const double l14[]={-0x1.f44f42306dd84p-5,0x1.e41f62e9dc20ap-4,0x1.8d74fe8d796cep-4,-0x0.0p+0,0x1.25af0c48d40c9p-8,0x1.3c018ccbc9740p-3,0x1.2d25793b30c44p-3,-0x0.0p+0};
s+=l14[((x[11]>5)<<0)|((x[10]>11)<<1)|((x[5]==2)<<2)];
static const double l15[]={-0x1.92ef70ca76640p-4,-0x0.0p+0,-0x1.5286ad5aa9658p-4,-0x0.0p+0,-0x1.cf10762c8b4a6p-5,0x1.8d0bf2798d35ep-4,0x1.416ab33d1e130p-6,0x1.37f0ff0f4fe2ap-4};
s+=l15[((x[4]>12)<<0)|((x[5]==2)<<1)|((x[4]>7)<<2)];
static const double l16[]={-0x1.7468ff7ad3ed8p-4,0x1.e5419faf2d3b2p-5,0x1.c6520dd4271f4p-6,-0x0.0p+0,-0x1.322bae9888bcdp-8,0x1.1b4170914c447p-3,0x1.104b704ae557dp-3,-0x0.0p+0};
s+=l16[((x[11]>5)<<0)|((x[10]>11)<<1)|((x[4]>7)<<2)];
static const double l17[]={-0x1.8c517365218a8p-4,-0x1.5aeef1274d4f2p-6,-0x1.571ba96b64509p-6,0x1.e9f655e72a553p-6,0x1.3e6a427dc20d5p-5,0x1.979bf64439434p-4,0x1.565a80f66d425p-4,0x1.6628c97000251p-4};
s+=l17[((x[4]>8)<<0)|((x[5]==2)<<1)|((x[10]>7)<<2)];
static const double l18[]={-0x1.544d6e5a4ac32p-4,0x1.de5906e0d985cp-5,0x1.26422f242890bp-7,-0x0.0p+0,-0x1.1752602c59c0ap-8,0x1.f3a093cbd712ap-4,0x1.f025e67b21502p-4,-0x0.0p+0};
s+=l18[((x[11]>5)<<0)|((x[10]>11)<<1)|((x[4]>6)<<2)];
static const double l19[]={-0x1.47cabda83c4a4p-7,0x1.172fd463c4e1dp-3,0x1.6e43a2fab41b5p-8,0x1.dc8d7866a8615p-5,-0x1.75b8fbc7eb59fp-4,0x1.4d7e27c457e8ap-6,0x1.db4137fd6e6d9p-7,0x1.9f08dd591e1f2p-5};
s+=l19[((x[4]>12)<<0)|((x[5]==2)<<1)|((x[9]==0)<<2)];
static const double l20[]={-0x1.3ac0ecb82055fp-4,0x1.b4d7b84c08146p-5,0x1.48350e8db9825p-6,0x1.b94cc2662b746p-5,-0x1.b79b809e85ed2p-8,0x1.ce040ef024c1cp-4,0x1.7ef735b3c75bbp-6,0x1.4b9432d24a6bbp-4};
s+=l20[((x[1]==5)<<0)|((x[4]>9)<<1)|((x[5]==2)<<2)];
static const double l21[]={-0x1.527e0df28da49p-8,0x1.c4e133d9922c5p-4,0x1.d35a4f37835a3p-4,-0x0.0p+0,-0x1.ccaf3fe036519p-4,-0x1.1b2f33608e717p-8,-0x1.ca1cf18bd5898p-9,-0x0.0p+0};
s+=l21[((x[11]>5)<<0)|((x[10]>11)<<1)|((x[6]==5)<<2)];
static const double l22[]={-0x1.fec302c18d879p-5,0x1.2bef4321eb3fbp-3,0x1.c7ebcca0deae7p-8,0x1.040ac3c848aa3p-4,0x1.2c5f80a4bf4a4p-5,0x1.8066ead0dc829p-4,-0x0.0p+0,-0x0.0p+0};
s+=l22[((x[4]>13)<<0)|((x[5]==2)<<1)|((x[5]==0)<<2)];
static const double l23[]={-0x1.23bf5eca9ed93p-8,0x1.76c95a4aed556p-4,-0x1.aab1a893d86bep-4,-0x1.2072dfb693f35p-7,0x1.a65d19f7b2b33p-4,0x1.22421783ea05ap-4,-0x1.0858699b9b8acp-7,0x1.79588777ca07ep-8};
s+=l23[((x[1]==5)<<0)|((x[6]==5)<<1)|((x[10]>11)<<2)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
