/* Direct-local regional composition inference; own pinned experimental weights. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
static void bad(void){fputs("invalid input or weights\n",stderr);exit(3);}
static unsigned char *load(const char *path, size_t *n) {
 FILE *f=fopen(path,"rb");if(!f)bad();if(fseek(f,0,SEEK_END))bad();
 long z=ftell(f);if(z<0||fseek(f,0,SEEK_SET))bad();*n=(size_t)z;
 unsigned char *p=malloc(*n?*n:1);if(!p||fread(p,1,*n,f)!=*n)bad();fclose(f);return p;
}
static int32_t u(const unsigned char *p){uint32_t a=(uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;return (int32_t)((int64_t)a-(a>INT32_MAX?INT64_C(4294967296):0));}
static int32_t take(const unsigned char *p,size_t n,size_t *pos){if(n-*pos<4)bad();int32_t v=u(p+*pos);*pos+=4;return v;}
typedef struct{int col,lo,span,l,r;} Node;
typedef struct{int major,k,cls[255],prior[255],cols[4];const int32_t *tab[4];} Leaf;
int main(int argc,char **argv){
 if(argc!=4)return 2;
 char *end;errno=0;long N=strtol(argv[3],&end,10);if(errno||end==argv[3]||*end||N<0)return 2;
 size_t nw,pos=0;unsigned char *w=load(argv[1],&nw);
 int d=take(w,nw,&pos),c=take(w,nw,&pos),nn=take(w,nw,&pos),nl=take(w,nw,&pos),root=take(w,nw,&pos);
 if(d<1||d>65535||c<1||c>255||nn<0||nn>15||nl!=nn+1||(nn?root!=0:root!=-1))bad();
 Node nodes[15];Leaf leaves[16];
 for(int i=0;i<nn;i++){
  Node v={take(w,nw,&pos),take(w,nw,&pos),take(w,nw,&pos),take(w,nw,&pos),take(w,nw,&pos)};
  if(v.col<0||v.col>=d||v.lo<0||v.lo>255||v.span<0||v.span>255-v.lo)bad();
  if((v.l>=0?(v.l<=i||v.l>=nn):(~v.l>=nl))||(v.r>=0?(v.r<=i||v.r>=nn):(~v.r>=nl)))bad();
  nodes[i]=v;
 }
 for(int j=0;j<nl;j++){
  Leaf *l=leaves+j;l->major=take(w,nw,&pos);l->k=take(w,nw,&pos);
  if(l->major<0||l->major>=c||l->k<0||l->k>c)bad();
  if(l->k){
   for(int i=0;i<l->k;i++){l->cls[i]=take(w,nw,&pos);if(l->cls[i]<0||l->cls[i]>=c||(i&&l->cls[i]<=l->cls[i-1]))bad();}
   for(int i=0;i<l->k;i++){l->prior[i]=take(w,nw,&pos);if(l->prior[i]<-1000000||l->prior[i]>0)bad();}
   for(int j1=0;j1<4;j1++){
    l->cols[j1]=take(w,nw,&pos);if(l->cols[j1]<0||l->cols[j1]>=d||nw-pos<(size_t)l->k*256*4)bad();
    /* Format is little-endian int32; measured host is little endian x86_64. malloc aligned, offsets multiples of four. */
    l->tab[j1]=(const int32_t *)(w+pos);
    for(int k=0;k<l->k*256;k++)if(l->tab[j1][k]<-1000000||l->tab[j1][k]>0)bad();
    pos+=(size_t)l->k*256*4;
   }
  }
 }
 if(pos!=nw)bad();
 size_t nx=0,xpos=0;unsigned char *x=N?load(argv[2],&nx):NULL;
 for(long i=0;i<N;i++){
  if(nx-xpos<4||u(x+xpos)!=d||nx-xpos-4<(size_t)d)bad();
  const unsigned char *q=x+xpos+4;xpos+=4+(size_t)d;
  int k=root;
  while(k>=0){Node t=nodes[k];k=(uint8_t)(q[t.col]-t.lo)<=t.span?t.l:t.r;}
  Leaf *l=leaves+~k;int pred=l->major;
  if(l->k){
   const int32_t *a=l->tab[0]+q[l->cols[0]]*l->k,*b=l->tab[1]+q[l->cols[1]]*l->k,*v=l->tab[2]+q[l->cols[2]]*l->k,*e=l->tab[3]+q[l->cols[3]]*l->k;
   int best=INT_MIN;
   for(int j=0;j<l->k;j++){int s=l->prior[j]+a[j]+b[j]+v[j]+e[j];if(s>best){best=s;pred=l->cls[j];}}
  }
  unsigned char rec[5]={1,0,0,0,(unsigned char)pred};if(fwrite(rec,1,5,stdout)!=5)bad();
 }
 free(x);free(w);return 0;
}
