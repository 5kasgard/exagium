#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
static void bad(void){fputs("invalid input or weights\n",stderr);exit(3);}
static unsigned char *load(const char *path,size_t *n){
 FILE*f=fopen(path,"rb");if(!f||fseek(f,0,SEEK_END))bad();
 long z=ftell(f);if(z<0||fseek(f,0,SEEK_SET))bad();*n=(size_t)z;
 unsigned char*p=malloc(*n?*n:1);if(!p||fread(p,1,*n,f)!=*n)bad();fclose(f);return p;
}
static uint32_t u32(const unsigned char*p){return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;}
static int32_t i32(const unsigned char*p){uint32_t a=u32(p);return (int32_t)((int64_t)a-(a>INT32_MAX?INT64_C(4294967296):0));}
static int16_t i16(const unsigned char*p){/* little endian, unaligned safe on the measured x86 host */
 uint16_t u=(uint16_t)p[0]|(uint16_t)p[1]<<8;return (int16_t)((int32_t)u-(u>INT16_MAX?65536:0));
}
static const unsigned char*take(const unsigned char*p,size_t n,size_t*pos,size_t k){if(*pos>n||k>n-*pos)bad();const unsigned char*v=p+*pos;*pos+=k;return v;}
static int32_t t32(const unsigned char*p,size_t n,size_t*pos){return i32(take(p,n,pos,4));}
typedef struct{int col,lo,span,l,r;} Node;
typedef struct{int col; const unsigned char *data,*ids,*offset;} Tab;
typedef struct{int major,k;const unsigned char*cls,*prior;Tab tab[4];int32_t *wide[4];int32_t wideprior[255];} Leaf;
static inline const unsigned char *lookup(const Tab*t,const unsigned char*pool,unsigned char val,int delta,int dict){
 return dict?pool+u32(t->offset+4*t->ids[val]):t->data+2*(size_t)delta*val;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 char*end;errno=0;long N=strtol(argv[3],&end,10);if(errno||end==argv[3]||*end||N<0)return 2;
 size_t nw,pos=0;unsigned char*w=load(argv[1],&nw);
 if(t32(w,nw,&pos)!=0x43505231)bad();
 int d=t32(w,nw,&pos),c=t32(w,nw,&pos),nn=t32(w,nw,&pos),nl=t32(w,nw,&pos),root=t32(w,nw,&pos),dict=t32(w,nw,&pos),po=t32(w,nw,&pos);
 if(d<1||d>65535||c<1||c>255||nn<0||nn>15||nl!=nn+1||(nn?root!=0:root!=-1)||(dict!=0&&dict!=1)||po<32||(size_t)po>nw||(!dict&&(size_t)po!=nw))bad();
 size_t bound=(size_t)po,pooln=nw-bound;const unsigned char*pool=w+bound;
 Node nodes[15];Leaf leaves[16];
 for(int i=0;i<nn;i++){
  Node v={t32(w,bound,&pos),t32(w,bound,&pos),t32(w,bound,&pos),t32(w,bound,&pos),t32(w,bound,&pos)};
  if(v.col<0||v.col>=d||v.lo<0||v.lo>255||v.span<0||v.span>255-v.lo)bad();
  if((v.l>=0?(v.l<=i||v.l>=nn):(~v.l>=nl))||(v.r>=0?(v.r<=i||v.r>=nn):(~v.r>=nl)))bad();
  nodes[i]=v;
 }
 for(int j=0;j<nl;j++){
  Leaf*l=leaves+j;l->major=t32(w,bound,&pos);l->k=t32(w,bound,&pos);
  if(l->major<0||l->major>=c||l->k<0||l->k==1||l->k>c)bad();
  if(!l->k)continue;
  int delta=l->k-1;l->cls=take(w,bound,&pos,(size_t)l->k);
  for(int i=0;i<l->k;i++)if(l->cls[i]>=c||(i&&l->cls[i]<=l->cls[i-1]))bad();
  l->prior=take(w,bound,&pos,2*(size_t)delta);
  for(int a=0;a<4;a++){
   Tab*t=l->tab+a;t->col=t32(w,bound,&pos);if(t->col<0||t->col>=d)bad();
   if(dict){
    int K=t32(w,bound,&pos);if(K<1||K>256)bad();
    t->ids=take(w,bound,&pos,256);t->offset=take(w,bound,&pos,4*(size_t)K);
    for(int q=0;q<256;q++)if(t->ids[q]>=K)bad();
    for(int q=0;q<K;q++){size_t off=u32(t->offset+4*q);if(off>pooln||2*(size_t)delta>pooln-off)bad();}
   }else t->data=take(w,bound,&pos,512*(size_t)delta);
  }
 }
 if(pos!=bound)bad();
 for(int j=0;j<nl;j++){
  Leaf*l=leaves+j;if(!l->k)continue;
  int K=l->k,delta=K-1;l->wideprior[0]=0;
  for(int a=1;a<K;a++)l->wideprior[a]=i16(l->prior+2*(a-1));
  for(int t=0;t<4;t++){
   l->wide[t]=malloc(256*(size_t)K*sizeof(int32_t));if(!l->wide[t])bad();
   for(int q=0;q<256;q++){
    const unsigned char *v=lookup(l->tab+t,pool,(unsigned char)q,delta,dict);
    int32_t *dst=l->wide[t]+q*K;dst[0]=0;
    for(int a=1;a<K;a++)dst[a]=i16(v+2*(a-1));
   }
  }
 }
 size_t nx=0,xpos=0;unsigned char*x=N?load(argv[2],&nx):NULL;
 for(long i=0;i<N;i++){
  if(xpos>nx||nx-xpos<4||u32(x+xpos)!=(uint32_t)d||nx-xpos-4<(size_t)d)bad();
  const unsigned char*q=x+xpos+4;xpos+=4+(size_t)d;
  int k=root;
  while(k>=0){Node t=nodes[k];k=(uint8_t)(q[t.col]-t.lo)<=t.span?t.l:t.r;}
  Leaf*l=leaves+~k;int pred=l->major;
  if(l->k){
   int K=l->k;
   const int32_t *a=l->wide[0]+q[l->tab[0].col]*K,*b=l->wide[1]+q[l->tab[1].col]*K,*v=l->wide[2]+q[l->tab[2].col]*K,*e=l->wide[3]+q[l->tab[3].col]*K;
   int best=INT_MIN;
   for(int j=0;j<K;j++){int s=l->wideprior[j]+a[j]+b[j]+v[j]+e[j];if(s>best){best=s;pred=l->cls[j];}}
  }
  unsigned char rec[5]={1,0,0,0,(unsigned char)pred};if(fwrite(rec,1,5,stdout)!=5)bad();
 }
 for(int j=0;j<nl;j++)if(leaves[j].k)for(int t=0;t<4;t++)free(leaves[j].wide[t]);
 free(x);free(w);return 0;
}
