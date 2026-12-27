// CPU rasterizer. Coordinates in camera space are right, down, forward.
// Occlusion is resolved before sensing limits, quantization or missing returns.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct V {
    float x, y, z;
    V operator+(V b) const { return {x+b.x, y+b.y, z+b.z}; }
    V operator-(V b) const { return {x-b.x, y-b.y, z-b.z}; }
    V operator*(float k) const { return {x*k, y*k, z*k}; }
    V operator/(V b) const { return {x/b.x, y/b.y, z/b.z}; }
};
float dot(V a, V b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
V cross(V a, V b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
template<typename T> V vec(const T* p) { return {float(p[0]),float(p[1]),float(p[2])}; }
struct Mat {
    V a,b,c;
    template<typename T> explicit Mat(const T* p): a(vec(p)), b(vec(p+3)), c(vec(p+6)) {}
    Mat(V a, V b, V c): a(a), b(b), c(c) {}
    V operator*(V v) const { return {dot(a,v), dot(b,v), dot(c,v)}; }
    V transpose(V v) const { return a*v.x+b*v.y+c*v.z; }
    Mat operator*(Mat m) const { return {m.transpose(a), m.transpose(b), m.transpose(c)}; }
};
struct RGB { uint8_t r,g,b; };
struct Node { int body, kind, vo, nv, fo, nf, r, g, b; };
struct Tri { int a,b,c; };
struct Vertex { V p,q; unsigned outside; };
constexpr float clip = .002f;

struct View {
    int w,h;
    float fx,fy,cx,cy;
    V light;
    RGB* rgb;
    float* inv; int* ids;

    RGB shade(const Node& n, V normal, V point) const {
        // Soft overhead area light with a neutral diffuse fill.
        float l = dot(normal,light) / std::sqrt(std::max(dot(normal,normal),1e-28f));
        if (dot(normal,point)>0) l=-l;
        float f = .83f+.13f*std::max(l,0.f)+.04f*l;
        return {uint8_t(n.r*f+.5f),uint8_t(n.g*f+.5f),uint8_t(n.b*f+.5f)};
    }
    V project(V v) const {
        float z=1.f/v.z;
        return {cx+fx*v.x*z,cy+fy*v.y*z,z};
    }
    void raster(V a, V b, V c, const Node& n, V A, V B, V C) {
        float xl=std::min({a.x,b.x,c.x}), xr=std::max({a.x,b.x,c.x});
        float yt=std::min({a.y,b.y,c.y}), yb=std::max({a.y,b.y,c.y});
        if (xr<0 || xl>w-1 || yb<0 || yt>h-1) return;
        int x0=std::max(0,int(std::ceil(xl))), x1=std::min(w-1,int(xr));
        int y0=std::max(0,int(std::ceil(yt))), y1=std::min(h-1,int(yb));
        if (x0>x1 || y0>y1) return;
        V e=b-a,d=c-a;
        float det=e.x*d.y-e.y*d.x;
        if (std::abs(det)<1e-9f) return;
        float id=1.f/det;
        RGB col=shade(n,cross(B-A,C-A),A);
        // Perspective-correct axial depth: 1/z is affine in pixel coordinates.
        for (int y=y0;y<=y1;++y) {
            float v=y-a.y, u0=x0-a.x;
            float s0=u0*d.y-v*d.x, t0=e.x*v-e.y*u0;
            int offset=y*w;
            for (int x=x0;x<=x1;++x) {
                float s=(s0+(x-x0)*d.y)*id,t=(t0-(x-x0)*e.y)*id;
                if (s<-.000002f || t<-.000002f || s+t>1.000002f) continue;
                float z=a.z+s*e.z+t*d.z;
                if (z>inv[offset+x]) {
                    inv[offset+x]=z;
                    rgb[offset+x]=col;ids[offset+x]=n.body;
                }
            }
        }
    }
    void triangle(const Vertex& a, const Vertex& b, const Vertex& c, const Node& n) {
        if (a.outside & b.outside & c.outside) return;
        if (std::min({a.p.z,b.p.z,c.p.z})>=clip) {
            // All CAD and box triangles have outward winding.
            if ((b.q.x-a.q.x)*(c.q.y-a.q.y) < (b.q.y-a.q.y)*(c.q.x-a.q.x))
                raster(a.q,b.q,c.q,n,a.p,b.p,c.p);
            return;
        }
        V in[4]={a.p,b.p,c.p,a.p}, poly[4];
        int k=0;
        for (int i=0;i<3;++i) {
            V p=in[i],q=in[i+1];
            if (p.z>=clip) poly[k++]=p;
            if ((p.z>=clip)!=(q.z>=clip))
                poly[k++]=p+(q-p)*((clip-p.z)/(q.z-p.z));
        }
        for (int j=2;j<k;++j)
            raster(project(poly[0]),project(poly[j-1]),project(poly[j]),n,a.p,b.p,c.p);
    }

    void curved(const Node& n, V center, Mat r, V size) {
        float radius=n.kind==1?std::max({size.x,size.y,size.z}):std::hypot(size.x,size.z);
        if (center.z+radius<clip) return;
        int x0=0,x1=w-1,y0=0,y1=h-1;
        if (center.z>radius+clip) {
            V q=project(center);
            float dx=(fx+std::abs(q.x-cx))*radius/(center.z-radius);
            float dy=(fy+std::abs(q.y-cy))*radius/(center.z-radius);
            x0=std::max(0,int(q.x-dx)); x1=std::min(w-1,int(q.x+dx));
            y0=std::max(0,int(q.y-dy)); y1=std::min(h-1,int(q.y+dy));
        }
        // Intersect in a local unit sphere or finite cylinder.
        V o=r.transpose(center)*(-1.f)/size;
        for (int y=y0;y<=y1;++y) for (int x=x0;x<=x1;++x) {
            V ray={(x-cx)/fx,(y-cy)/fy,1};
            V d=r.transpose(ray)/size;
            float a,b,c;
            if (n.kind==1) {
                a=dot(d,d); b=dot(o,d); c=dot(o,o)-1;
            } else {
                a=d.x*d.x+d.y*d.y; b=o.x*d.x+o.y*d.y; c=o.x*o.x+o.y*o.y-1;
            }
            float disc=b*b-a*c;
            if (disc<0) continue;
            float root=std::sqrt(disc);
            float lo=(-b-root)/std::max(a,1e-20f), hi=(-b+root)/std::max(a,1e-20f);
            bool cap=false;
            if (n.kind==2) {
                if (a<1e-16f) { if (c>0) continue; lo=-1e6f; hi=1e6f; }
                if (std::abs(d.z)>1e-12f) {
                    float l=(-1-o.z)/d.z, u=(1-o.z)/d.z;
                    if (l>u) std::swap(l,u);
                    cap=l>lo;
                    lo=std::max(lo,l); hi=std::min(hi,u);
                } else if (std::abs(o.z)>1) continue;
            }
            int i=y*w+x;
            if (lo>hi || lo<clip || 1.f/lo<=inv[i]) continue;
            V normal=o+d*lo;
            if (n.kind==2) normal=cap?V{0,0,normal.z}:V{normal.x,normal.y,0};
            inv[i]=1.f/lo;
            ids[i]=n.body;rgb[i]=shade(n,r*(normal/size),ray);
        }
    }
};

uint32_t random32(uint32_t x) {
    x ^= x>>16; x *= 0x7feb352dU; x ^= x>>15; x *= 0x846ca68bU; return x^(x>>16);
}
uint32_t fold(uint64_t x) { return random32(uint32_t(x)+random32(uint32_t(x>>32))); }

void sense(View v, float* z, const float* cal, uint32_t key) {
    float step=cal[6], jitter=cal[7], holes=cal[8];
    int w=v.w,h=v.h;
    for (int y=0;y<h;++y) {
        int j=y*w;
        for (int x=0;x<w;++x,++j) {
            float u=v.inv[j];
            z[j]=0;
            if (u==0) continue;
            float depth=1.f/u;
            if (depth<cal[4] || depth>cal[5]) continue;
            // Spatially correlated dropouts, extra losses at depth discontinuities.
            uint32_t r=random32(key+j), block=random32((key^0x45ef900dU)+(y/2)*w+x/2);
            bool edge=(x && std::abs(u-v.inv[j-1])>.018f*u*u)
                   || (y && std::abs(u-v.inv[j-w])>.018f*u*u);
            if ((block&65535)<holes*65536*.60f ||
                (r&65535)<65536*(holes*.30f+(edge?.115f:0.f))) continue;
            // Four independent uniforms, plus a low-frequency common component.
            uint32_t b=random32(r+0x6c8e9cf5U);
            int sum=int(b&255)+int((b>>8)&255)+int((b>>16)&255)+int(b>>24)-510;
            float n=.96f*sum*(1.f/147.8f)+.28f*(int(block>>16)-32768)*(1.f/18918.f);
            z[j]=int((depth+jitter*n)/step+.5f)*step;
        }
    }
}
} // namespace

extern "C" void opal_pair(int w, int h, int count, const Node* nodes,
                          const V* verts, const Tri* faces, const double* pos,
                          const double* rot, const float* cal, uint64_t frame,
                          uint64_t seed, RGB* rgb, float* z, float* ideal, int* ids) {
    std::vector<float> buf(w*h);
    std::vector<Vertex> tmp;
    for (int eye=0;eye<2;++eye) {
        const float* extr=cal+9+12*eye;
        V origin=vec(extr);
        Mat cam(extr+3);
        std::fill(buf.begin(),buf.end(),0.f);
        std::fill_n(rgb,w*h,RGB{92,92,92});
        View v{w,h,cal[0],cal[1],cal[2],cal[3],cam*V{-.32f,-.24f,.916515f},rgb,buf.data(),ids+w*h*eye};
        for (int k=0;k<count;++k) {
            const Node& n=nodes[k];
            Mat r=cam*Mat(rot+9*n.body);
            V t=cam*(vec(pos+3*n.body)-origin);
            const V* p=verts+n.vo;
            if (n.kind) {
                v.curved(n,t+r*p[0],r,p[1]);
                continue;
            }
            tmp.resize(n.nv);
            for (int i=0;i<n.nv;++i) {
                V a=t+r*p[i];
                V q=a.z>=clip?v.project(a):V{};
                unsigned mask = (q.x<0) | ((q.y<0)<<1) | ((q.x>w-1)<<2) | ((q.y>h-1)<<3) | ((a.z<clip)<<4);
                tmp[i]={a,q,mask};
            }
            for (int i=0;i<n.nf;++i) {
                Tri f=faces[n.fo+i];
                v.triangle(tmp[f.a],tmp[f.b],tmp[f.c],n);
            }
        }
        for(int j=0;j<w*h;++j)ideal[eye*w*h+j]=buf[j]>0 ? 1.f/buf[j] : 0.f;
        rgb+=w*h;
        z+=w*h;
    }
}
