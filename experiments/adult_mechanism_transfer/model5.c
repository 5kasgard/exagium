#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.45aba0ddf4d78p-4,0x1.b8afbc574bb99p+0,-0x1.1ec05e456457ap-1,0x1.182fabbc8765cp+0,0x1.9fbb9aaa9bde6p-1,0x1.d3c64fb16d956p+0,-0x1.3474ec9a459a6p-2,0x1.76247d0bae274p+0};
s+=l0[((x[10]>11)<<0)|((x[5]==4)<<1)|((x[4]>11)<<2)];
static const double l1[]={-0x1.d1cc2d959a602p-2,-0x1.832ea3ecd45dfp-5,-0x1.067fad96e8a8ep-1,-0x1.e3fe80344a666p-2,-0x1.71ad778b107b3p-2,0x1.8547d0f87e8aep-2,-0x1.0a8f08df9cd16p-1,-0x1.4e4730eebe19bp-2};
s+=l1[((x[0]>13)<<0)|((x[5]==0)<<1)|((x[4]>8)<<2)];
static const double l2[]={0x1.f5026cb08a174p-6,-0x1.c102db6ee8e11p-2,0x1.7368dff51c284p-2,-0x1.ff1d207b64063p-4,-0x1.a13ae1eb92e16p-2,-0x0.0p+0,-0x1.8ad72f28e8371p-5,-0x0.0p+0};
s+=l2[((x[5]==4)<<0)|((x[12]>21)<<1)|((x[5]==0)<<2)];
static const double l3[]={-0x1.846a6af0ceb27p-3,0x1.c2cd4a8c485ebp-2,-0x1.552b6f045438cp-2,0x1.266e32a60130bp-2,0x1.0db08e894271fp-3,0x1.1739fd9e6ca4dp-1,-0x1.0e55358338d77p-2,0x1.ef37b925ec7dap-2};
s+=l3[((x[10]>7)<<0)|((x[9]==0)<<1)|((x[0]>19)<<2)];
static const double l4[]={-0x1.d411a0e71cacdp-2,-0x1.55470670a84aep-2,-0x1.325489aa0c51bp-2,0x1.a8f4ae2159fb3p-5,-0x1.706293fa6d372p-3,0x1.25701d02a3700p-2,0x1.b211fda1ba2f8p-2,0x1.078e98de3dae3p-1};
s+=l4[((x[12]>17)<<0)|((x[4]>7)<<1)|((x[10]>11)<<2)];
static const double l5[]={0x1.81b9f4be5895fp-5,-0x1.44e6b96c96147p-2,-0x1.90ec1f2482f7fp-2,-0x1.792749f54de32p-2,0x1.3a6f9a9c43567p-2,0x1.58ceee70d73fbp-2,-0x1.c1c38dcd46bd4p-4,0x1.fd8ffcdca57b9p-6};
s+=l5[((x[5]==4)<<0)|((x[7]==4)<<1)|((x[4]>12)<<2)];
static const double l6[]={-0x1.888439ab4a9c4p-2,-0x1.9a410a91496d0p-2,0x1.ca11fe659262fp-5,-0x1.60ad2f85aadf2p-2,-0x1.7238aa89ee44ap-2,0x1.5a19d22ec90dfp-4,-0x1.ddcf91ee1cb45p-2,-0x1.1097d0416824dp-1};
s+=l6[((x[6]==8)<<0)|((x[0]>8)<<1)|((x[5]==5)<<2)];
static const double l7[]={-0x1.155db28dc07f8p-2,0x1.d8c7410655d56p-6,0x1.05ca490e8e27fp-2,0x1.b99542c56fc02p-2,-0x1.8cd464ce719acp-2,-0x1.b159eb7ae9a46p-3,0x1.a1f16fe71f665p-3,0x1.6673fedd137c5p-2};
s+=l7[((x[12]>15)<<0)|((x[10]>11)<<1)|((x[5]==0)<<2)];
static const double l8[]={-0x1.fd06d0d4ac79bp-3,0x1.2725325ca0950p-7,-0x1.1fa43e67d253ap-2,-0x1.5cdab04693dd6p-2,-0x0.0p+0,0x1.a8c3105e66585p-4,-0x0.0p+0,-0x1.77e0cd73956a7p-6};
s+=l8[((x[4]>7)<<0)|((x[5]==4)<<1)|((x[4]>9)<<2)];
static const double l9[]={-0x1.eff56c032b725p-3,-0x1.384227dbe1a31p-2,0x1.6c3821903ef08p-5,-0x1.90ff996c77cd3p-2,-0x0.0p+0,-0x0.0p+0,-0x1.d9cf0274e815ap-3,-0x1.213a1980b4de0p-3};
s+=l9[((x[5]==5)<<0)|((x[0]>10)<<1)|((x[0]>46)<<2)];
static const double l10[]={0x1.1c8a48fe82abdp-6,0x1.7c79d201af2fbp-2,-0x1.664425bf5a08ep-2,0x1.658976273cb00p-3,-0x1.913581d63016fp-3,0x1.ca6a1b814987ep-3,-0x1.0e7b88b8a064dp-3,0x1.ed41fcb5657f4p-3};
s+=l10[((x[10]>11)<<0)|((x[7]==4)<<1)|((x[5]==0)<<2)];
static const double l11[]={0x1.351fe16d4e331p-6,-0x1.f77f6b9fc1caep-3,0x1.bfd61b9c9f5a8p-3,-0x1.1c6f1626dc525p-3,-0x1.3e0d5d7bc3696p-3,-0x1.2f1c4dcbf4310p-2,0x1.fa36a040d0f92p-2,0x1.2e9dd9f83eaf8p-3};
s+=l11[((x[6]==8)<<0)|((x[4]>13)<<1)|((x[5]==4)<<2)];
static const double l12[]={-0x1.099373914bc50p-3,-0x1.466e227197161p-2,-0x1.ad7d3176bf12bp-7,-0x1.71b6bdc3e8935p-4,-0x1.279a604a46666p-2,0x1.ecbba84cd58e8p-9,0x1.00cdaf72f33afp-2,0x1.d1218e185ac5cp-3};
s+=l12[((x[4]>4)<<0)|((x[1]==5)<<1)|((x[0]>7)<<2)];
static const double l13[]={-0x1.70f571fd443edp-5,0x1.0754e8d623a1fp-1,-0x0.0p+0,-0x0.0p+0,0x1.45145801dbe4ap-4,0x1.a16566f36e670p-2,-0x1.16165f0751b1bp-3,-0x1.8be2d357e8eb9p-3};
s+=l13[((x[10]>15)<<0)|((x[0]>44)<<1)|((x[0]>27)<<2)];
static const double l14[]={-0x1.57ec2c3f13cacp-3,-0x1.a21a1a33be3ebp-8,-0x1.fb8d607ed1458p-4,-0x1.468f7bf09439ep-5,0x1.6a9911d9a844ep-7,0x1.961482a2f9005p-4,0x1.1df61683005dap-6,-0x1.9556e01b6a680p-3};
s+=l14[((x[8]==4)<<0)|((x[1]==6)<<1)|((x[12]>24)<<2)];
static const double l15[]={-0x1.718205e137d9dp-6,0x1.2e1325774fa98p-3,-0x1.14e2e1e9d672dp-4,-0x1.2945b96adbbe8p-3,-0x1.ed44128464d5dp-4,-0x0.0p+0,0x1.8b14cf38141efp-2,-0x0.0p+0};
s+=l15[((x[6]==10)<<0)|((x[1]==2)<<1)|((x[6]==11)<<2)];
static const double l16[]={0x1.09399afee63b9p-6,-0x1.6ce0202c30155p-2,-0x1.cd12230749818p-3,-0x0.0p+0,0x1.bc800fb88f724p-6,-0x1.deb5e1634f39ep-5,0x1.1e43384846c58p-5,-0x0.0p+0};
s+=l16[((x[5]==5)<<0)|((x[5]==0)<<1)|((x[12]>24)<<2)];
static const double l17[]={-0x1.6150c021f4fd8p-3,-0x1.235e25c98b265p-3,0x1.5dca11c8d0856p-3,-0x1.f89f889405062p-7,-0x1.c6b7e958fc23ap-5,0x1.df8e8bd0f5b11p-5,0x1.399842fe4b04dp-6,-0x1.06f25e45e0080p-3};
s+=l17[((x[0]>20)<<0)|((x[1]==6)<<1)|((x[12]>15)<<2)];
static const double l18[]={-0x1.7bd1085b285bfp-4,-0x0.0p+0,-0x1.7aa22c020fc1cp-3,-0x1.4ae65820536b4p-3,-0x1.2e3bb54bd54c7p-2,0x1.4e67d3c01816ap-2,0x1.c0f2ff52b59c9p-9,0x1.0231c1302d970p-2};
s+=l18[((x[10]>11)<<0)|((x[0]>7)<<1)|((x[4]>4)<<2)];
static const double l19[]={0x1.dcd6a7b14a591p-9,0x1.7d60b7379325dp-5,0x1.45b909c770dfdp-4,-0x1.5d2b1f693317ep-2,-0x1.94b64adf2e901p-5,0x1.dad74fa933be4p-3,-0x1.808cbdce0a10fp-3,-0x1.4eacb35cfcd2cp-3};
s+=l19[((x[7]==4)<<0)|((x[9]==0)<<1)|((x[5]==0)<<2)];
static const double l20[]={0x1.5afff3490071ep-6,-0x1.c2eb30665d62fp-3,-0x1.76452c14ee347p-3,-0x1.3c4f58e52c6a5p-4,0x1.ab8b457d8247ep-8,0x1.d617ddc74f083p-7,0x1.ff90d9dafd26ep-5,0x1.31b73ab1fb96ep-5};
s+=l20[((x[0]>51)<<0)|((x[5]==4)<<1)|((x[12]>21)<<2)];
static const double l21[]={-0x1.8c96b099a2935p-6,0x1.800a89106ad09p-2,-0x1.218d39725d104p-7,-0x1.443d080aaf1c0p-2,0x1.488b05949eb22p-5,0x1.aaeb1e02f5051p-2,-0x1.9148df0e123f2p-4,0x1.da14937b45a0dp-4};
s+=l21[((x[10]>15)<<0)|((x[0]>38)<<1)|((x[4]>9)<<2)];
static const double l22[]={-0x1.418546bf97d8ep-5,-0x1.6ec7a6d61a4d4p-4,0x1.0f18e3ac9c273p-5,-0x1.95a0952a7adecp-3,0x1.3af848530c6e0p-8,0x1.3198a74ba2769p-4,-0x1.7894a3ff2a02ep-5,0x1.8cf716025d90cp-4};
s+=l22[((x[6]==8)<<0)|((x[0]>20)<<1)|((x[12]>32)<<2)];
static const double l23[]={-0x1.c5661b73d0479p-7,-0x1.65ba2624d7ee1p-3,-0x1.79eb5c087fc74p-3,0x1.58e8c793b8bc1p-5,0x1.9754715cc07a8p-9,-0x1.224de2819099ep-2,0x1.10cb396b38717p-4,0x1.5c4bc0a6efcd1p-2};
s+=l23[((x[5]==5)<<0)|((x[4]>12)<<1)|((x[0]>16)<<2)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
