#include <cstdint>
#include <cmath>
#include <algorithm>
using namespace std;
static inline uint32_t bits(uint32_t x) {
 x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);
}
static inline float dev(uint32_t b){return (int(b&255)+int((b>>8)&255)+int((b>>16)&255)+int(b>>24)-510)*.006765875f;}
extern "C" void sensor(unsigned seed,int frame,float light,float material,unsigned char* rgb,const float* z,float* out){
 constexpr int w=336,h=320;constexpr float fb=338*.05;
 for(int y=0;y<2*h;y++){
  // Left-to-right disparity visibility approximation with a 50 mm baseline.
  float zr[w];fill_n(zr,w,100.f);
  for(int x=0;x<w;x++){
   float d=z[y*w+x];if(d<.06f) continue;
   int u=floorf(x+.5f-fb/d);
   if(u>=0)zr[u]=min(zr[u],d);
  }
  for(int x=0;x<w;x++){
   int k=y*w+x;float d=z[k];out[k]=0;
   uint32_t r=bits((seed+frame*11939u)^k),group=bits((seed+uint32_t(frame/4)*98741u)^(y/4*w+x/4));
   auto p=rgb+3*k;
   int I=p[0]+p[1]+p[2];
   float shade=light*(1+.002f*dev(r)+.006f*dev(group));
   for(int j=0;j<3;j++)p[j]=clamp(int(p[j]*shade+.5f),0,255);
   if(d<.105f||d>1.6f)continue;
   float dx=x>0?z[k-1]-d:0,dy=y%h?z[k-w]-d:0;
   int u=floorf(x+.5f-fb/d);bool occluded=u>=0&&zr[u]+.009f<d;
   bool edge=fabs(dx)>.014f||fabs(dy)>.014f;
   float slope=min(1.f,90.f*(abs(dx)+abs(dy)));
   float dark=clamp((345-I*light)/345.f,0.f,1.f);
   if((group&65535)<530 || (r&65535)<65536.f*(.008f+.02f*slope+.041f*dark*material+.1f*edge+.69f*occluded))continue;
   float disp=fb/d+(.031f+.011f*slope+.011f*dark*material)*(.79f*dev(bits(r))+.61f*dev(bits(group)));
   if(edge&&((r>>16)&255)<18){float other=d+(abs(dx)>abs(dy)?dx:dy);if(other>.105f)disp=.8f*disp+.2f*fb/other;}
   float depth=fb/(roundf(disp*32.f)/32.f);
   if(depth>=.105f&&depth<=1.6f)out[k]=roundf(1000*depth)*.001f;
  }
 }
}
