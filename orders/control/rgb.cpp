#include <cmath>
#include <cstdint>
extern "C" int clouds(int n,int nc,const unsigned char *rgb,const float *z,const double *cal,const double *colors,int32_t *label,float *pt){
 int cnt=0;
 for (int k=0;k<n;k++){
  float d=z[k];if(!(d>.105f && d<1.6f))continue;
  const unsigned char *p=rgb+k*3; double t=p[0]+p[1]+p[2];int l=nc;
  if(t>25 && (abs(p[0]-p[1])+abs(p[1]-p[2])>.12*t)){
   double a=p[0]/t,b=p[1]/t,c=p[2]/t,best=.0064;
   for(int j=0;j<nc;j++){
    double x=colors[j*3]-a,y=colors[j*3+1]-b,w=colors[j*3+2]-c;
    if(x*x+y*y+w*w<best){best=x*x+y*y+w*w;l=j;}
   }
  }
  int u=k%336,v=(k/336)%320;if(l==nc&&(u%5||v%5))continue;
  const double *m=cal+12*(k/(336*320));
  double x=d*(u-167.5)/338.,y=d*(v-159.5)/338.;
  label[cnt]=l;for(int i=0;i<3;i++)pt[cnt*3+i]=m[i]+x*m[3+i]+y*m[6+i]+d*m[9+i];
  cnt++;
 }
 return cnt;
}
