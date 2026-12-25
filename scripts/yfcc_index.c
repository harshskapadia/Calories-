// stdin: whole 1024-byte SQLite pages of yfcc100m_dataset; stdout: CC BY / BY-SA photos as TSV (url-decoded text)
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#define P 1024
static int vi(const uint8_t*p,uint64_t*v){uint64_t r=0;for(int i=0;i<9;i++){if(i==8){r=(r<<8)|p[i];*v=r;return 9;}r=(r<<7)|(p[i]&127);if(!(p[i]&128)){*v=r;return i+1;}}return 9;}
static int hx(int c){if(c>='0'&&c<='9')return c-'0';c|=32;if(c>='a'&&c<='f')return c-'a'+10;return -1;}
static void put(const uint8_t*s,int n){for(int i=0;i<n;i++){int c=s[i];if(c=='+')c=' ';else if(c=='%'&&i+2<n&&hx(s[i+1])>=0&&hx(s[i+2])>=0){c=hx(s[i+1])*16+hx(s[i+2]);i+=2;}if(c=='\t'||c=='\n'||c=='\r'||c==0)c=' ';putchar_unlocked(c);}}
int main(){static uint8_t b[P+16];static char ob[1<<20];setvbuf(stdout,ob,_IOFBF,sizeof ob);unsigned long rows=0,big=0,kept=0;
while(fread(b,1,P,stdin)==P){if(b[0]!=13)continue;int n=b[3]<<8|b[4];if(n>300)continue;
 for(int c=0;c<n;c++){int o=b[8+2*c]<<8|b[9+2*c];if(o<8||o>P-8)continue;const uint8_t*p=b+o;uint64_t pl,id,h,t;p+=vi(p,&pl);p+=vi(p,&id);rows++;
  if(pl>P-35){big++;continue;}if(p+pl>b+P)continue;const uint8_t*r=p;int k=vi(p,&h);if(h>pl)continue;const uint8_t*q=p+k,*e=p+h,*d=p+h;
  const uint8_t*f[23];int l[23];int i=0;for(;i<23&&q<e;i++){q+=vi(q,&t);int L=t>=12?(int)((t-12)/2):(t==5?6:t==6||t==7?8:t>=8?0:(int)t);f[i]=d;l[i]=L;d+=L;}
  if(i<23||d>r+pl)continue;
  int sa;if(l[15]==19&&!memcmp(f[15],"Attribution License",19))sa=0;else if(l[15]==30&&!memcmp(f[15],"Attribution-ShareAlike License",30))sa=1;else continue;
  if(l[22]&&f[22][0]==1)continue; // a video
  kept++;fwrite(f[14],1,l[14],stdout);putchar('\t');fputs(sa?"by-sa":"by",stdout);putchar('\t');fwrite(f[1],1,l[1],stdout);putchar('\t');put(f[6],l[6]);putchar('\t');put(f[8],l[8]);putchar('\n');}}
fprintf(stderr,"%lu rows %lu long %lu kept\n",rows,big,kept);}
