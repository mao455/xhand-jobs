// Calibrated pinhole projection. Scan lines interpolate reciprocal axial depth.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct V {
    float x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(float a) const {return {a*x,a*y,a*z};}
};
inline V read(const float *t) {return {t[0],t[1],t[2]};}
inline V read(const double *t) {return {float(t[0]),float(t[1]),float(t[2])};}
inline V cross(V a,V b){return {a.y*b.z-b.y*a.z,a.z*b.x-b.z*a.x,a.x*b.y-b.x*a.y};}
inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
struct Mat {
    V r[3];
    V operator*(V a) const {return {dot(r[0],a),dot(r[1],a),dot(r[2],a)};}
};
struct Sample {float inverse; uint32_t color; int id;};
constexpr float clipZ = .001f;

struct View {
    int w,h;
    float fx,fy,cx,cy;
    V light;
    Sample *buffer; int id;
    V project(V p) const {
        float inv=1.f/p.z;
        return {p.x*fx*inv+cx,p.y*fy*inv+cy,inv};
    }
    inline void raster(V a,V b,V c,V normal,uint32_t base) const {
        V d=b-a,e=c-a;
        float det=d.x*e.y-e.x*d.y;
        if(det>=-1e-9f) return;
        float left=std::min(a.x,std::min(b.x,c.x));
        float right=std::max(a.x,std::max(b.x,c.x));
        if(right<0 || left>w-1 || std::ceil(left)>right) return;
        if(a.y>b.y) std::swap(a,b);
        if(b.y>c.y) std::swap(b,c);
        if(a.y>b.y) std::swap(a,b);
        int y0=std::max(0,int(std::ceil(a.y))), y2=std::min(h-1,int(std::floor(c.y)));
        if(y0>y2) return;
        float dx=(d.z*e.y-e.z*d.y)/det, dy=(e.z*d.x-d.z*e.x)/det;
        float outer=(c.x-a.x)/(c.y-a.y);
        float up=(b.x-a.x)/std::max(1e-15f,b.y-a.y);
        float down=(c.x-b.x)/std::max(1e-15f,c.y-b.y);
        float lambert=dot(normal,light)/std::sqrt(std::max(1e-30f,dot(normal,normal)));
        float intensity=.81f+.19f*std::max(0.f,lambert);
        auto channel=[=](int shift){return uint32_t(((base>>shift)&255)*intensity+.5f)<<shift;};
        uint32_t color=channel(0)|channel(8)|channel(16);
        for(int y=y0;y<=y2;y++){
            float l=a.x+(y-a.y)*outer;
            float r=(y<b.y || b.y==c.y) ? a.x+(y-a.y)*up : b.x+(y-b.y)*down;
            int start=std::max(0,int(std::ceil(std::min(l,r)-.0001f)));
            int end=std::min(w-1,int(std::floor(std::max(l,r)+.0001f)));
            Sample *line=buffer+y*w;
            float row=a.z+(y-a.y)*dy;
            for(int x=start;x<=end;++x){
                float inv=row+(x-a.x)*dx;
                if(inv>line[x].inverse) line[x]={inv,color,id};
            }
        }
    }
    void clip(V a,V b,V c,V n,uint32_t color) const {
        V q[4],last=c;
        int k=0;
        for(V p:{a,b,c}){
            if((last.z>=clipZ)!=(p.z>=clipZ))
                q[k++]=project(last+(p-last)*((clipZ-last.z)/(p.z-last.z)));
            if(p.z>=clipZ) q[k++]=project(p);
            last=p;
        }
        for(int i=2;i<k;i++) raster(q[0],q[i-1],q[i],n,color);
    }
};

// Per-exposure stream. A second, spatially coarse field gives clustered holes
// and common-mode errors without keeping any history between frames.
uint64_t mix(uint64_t a) {
    a=(a^(a>>30))*0xbf58476d1ce4e5b9ULL;
    a=(a^(a>>27))*0x94d049bb133111ebULL;
    return a^(a>>31);
}
struct Noise {
    uint64_t state;
    uint32_t next(){
        state ^= state>>12; state ^= state<<25; state ^= state>>27;
        return uint32_t((state*2685821657736338717ULL)>>32);
    }
    float unit(){
        uint32_t x=next();
        return (int((x&255)+((x>>8)&255)+((x>>16)&255)+(x>>24))-510)*.006765875f;
    }
};
void sense(const Sample *s,int w,int h,const double *par,uint64_t key,uint8_t *rgb,float *depth){
    Noise rng{key|1};
    float lo=par[4],hi=par[5],step=par[6],sigma=par[7],drop=par[8];
    uint32_t clusterLimit=uint32_t(.4*drop*4294967296.);
    uint32_t dropLimit=uint32_t(.6*drop*4294967296.);
    std::vector<float> common(w);
    std::vector<uint8_t> lost(w);
    int offset=rng.next()%3;
    for(int y=0;y<h;y++){
        if(!y || (y+offset)%3==0){
            int start=-int(rng.next()%3);
            for(int j=start;j<w;j+=3){
                float shared=.4f*rng.unit();
                int missing=rng.next()<clusterLimit;
                for(int x=std::max(j,0);x<std::min(j+3,w);x++){
                    common[x]=shared;
                    lost[x]=missing;
                }
            }
        }
        for(int x=0;x<w;x++,s++,rgb+=3,depth++){
            uint32_t bits=rng.next();
            int shade=int((bits>>1)&1)-int(bits&1);
            uint32_t c=s->inverse>0 ? s->color : 0x555555;
            rgb[0]=(c&255)+shade;
            rgb[1]=((c>>8)&255)+shade;
            rgb[2]=(c>>16)+shade;
            float err=.916515f*rng.unit()+common[x];
            *depth=0;
            if(lost[x] || bits<dropLimit || s->inverse<=0) continue;
            float z=1.f/s->inverse;
            if(z<lo || z>hi) continue;
            float measured=int((z+sigma*err)/step+.5f)*step;
            if(measured>=lo && measured<=hi) *depth=measured;
        }
    }
}
}

extern "C" void draw(int w,int h,int ng,const double *par,const int *groups,const float *vertices,
                     const int *faces,const double *xpos,const double *xmat,uint64_t seed,
                     uint64_t frame,uint8_t *rgb,float *depth,float* ideal,int* ids) {
    std::vector<Sample> screen(w*h);
    std::vector<V> camera,projected;
    for(int eye=0;eye<2;eye++){
        if(eye) std::fill(screen.begin(),screen.end(),Sample{0,0,0});
        const double *r=par+15+9*eye;
        Mat rot{{read(r),read(r+3),read(r+6)}};
        V origin=read(par+9+eye*3);
        View view{w,h,float(par[0]),float(par[1]),float(par[2]),float(par[3]),
                  rot*V{-.24f,-.32f,.916515f},screen.data()};
        for(int i=0;i<ng;i++){
            const int *g=groups+i*6;view.id=g[0];
            const float *v=vertices+3*g[1];
            const double *axes=xmat+9*g[0];
            V offset=rot*(read(xpos+3*g[0])-origin);
            Mat transform;
            for(int k=0;k<3;k++){
                V row=rot.r[k];
                transform.r[k]=read(axes)*row.x+read(axes+3)*row.y+read(axes+6)*row.z;
            }
            int nv=g[2];
            camera.resize(nv);
            projected.resize(nv);
            float xmin=w,xmax=-1,ymin=h,ymax=-1;
            bool near=false;
            for(int j=0;j<nv;j++){
                V q=transform*read(v+3*j)+offset;
                camera[j]=q;
                if(q.z<clipZ){near=true;continue;}
                V p=view.project(q);
                projected[j]=p;
                xmin=std::min(xmin,p.x); xmax=std::max(xmax,p.x);
                ymin=std::min(ymin,p.y); ymax=std::max(ymax,p.y);
            }
            if(!near && (xmin>w-1 || xmax<0 || ymin>h-1 || ymax<0)) continue;
            const int *f=faces+g[3]*3;
            for(int j=0;j<g[4];j++,f+=3){
                V a=camera[f[0]], b=camera[f[1]], c=camera[f[2]];
                V n=cross(b-a,c-a);
                if(near && (a.z<clipZ || b.z<clipZ || c.z<clipZ))
                    view.clip(a,b,c,n,g[5]);
                else
                    view.raster(projected[f[0]],projected[f[1]],projected[f[2]],n,g[5]);
            }
        }
        uint64_t key=mix(seed ^ mix(frame+0x9e3779b97f4a7c15ULL) ^ mix(eye+1357));
        for(int k=0;k<w*h;k++){
            auto a=screen[k]; int j=eye*w*h+k; ids[j]=a.id;
            ideal[j]=(a.inverse>0 ? 1.f/a.inverse : 0.f);
            uint32_t c=a.inverse>0?a.color:0x555555;
            for(int ch=0;ch<3;ch++)rgb[3*j+ch]=c>>(8*ch);
        }
    }
}
