#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
static unsigned char predict(const unsigned char *x) {
double s=-0x1.27a7329d456aap+0;
static const double l0[]={-0x1.3f36e639c9a98p-2,0x1.1249ace116cd4p-2,0x1.c08c466035e53p-1,0x1.296a38353dc50p+0};
s+=l0[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l1[]={-0x1.14dce619a6897p-2,0x1.49abd1b75fb55p-3,0x1.e92896b621ce5p-2,0x1.1e9ce3ccd1098p-1};
s+=l1[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l2[]={-0x1.e0c157bd65aa2p-3,0x1.ace625c34aed3p-4,0x1.6501ee37f0db9p-2,0x1.bd92c81a801bep-2};
s+=l2[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l3[]={-0x1.a5f912c3ea787p-3,0x1.169512758ce21p-4,0x1.1472ce836c464p-2,0x1.443448802004cp-2};
s+=l3[((x[5]==2)<<0)|((x[10]>7)<<1)];
static const double l4[]={-0x1.5e35635ecceb0p-3,0x1.804e05b96ed48p-5,0x1.cbb227254370bp-3,0x1.5a66bc68a2b0dp-2};
s+=l4[((x[5]==2)<<0)|((x[10]>11)<<1)];
static const double l5[]={-0x1.98681170d4fb0p-4,-0x1.1082664bdcc08p-2,0x1.071577375b17ep-4,-0x1.289a16439ffd5p-2};
s+=l5[((x[6]==8)<<0)|((x[5]==2)<<1)];
static const double l6[]={-0x1.53f028ee8f217p-10,-0x1.025fa395d3b34p-2,0x1.23a20d561527ap-2,0x1.f56bdd1af9814p-5};
s+=l6[((x[6]==8)<<0)|((x[10]>11)<<1)];
static const double l7[]={-0x1.cb5a189fefb46p-4,0x1.6a2f549273837p-6,0x1.3afdfc1364b67p-3,0x1.1f8384b1638cdp-2};
s+=l7[((x[5]==2)<<0)|((x[10]>11)<<1)];
return s>0;}
int main(int argc,char **argv){if(argc!=3)return 2; FILE *f=fopen(argv[1],"rb"); if(!f)return 3; long N=atol(argv[2]); unsigned char a[18],out[5]={1,0,0,0,0};
for(long i=0;i<N;i++){if(fread(a,1,18,f)!=18||a[0]!=14||a[1]||a[2]||a[3])return 3;out[4]=predict(a+4);if(fwrite(out,1,5,stdout)!=5)return 3;}fclose(f);return 0;}
