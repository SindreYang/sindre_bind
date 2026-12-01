// CPU 光栅化及像素属性反投影原生模块，独立于图形上下文。
// Modified CPU-only rasterizer from Tencent Hunyuan3D-2.1.
// Upstream blobs: rasterizer.cpp b3ff69f5abe309be2784303d384524774708c2a3; rasterizer.h cf4f9870bda0714763e4236f85293ca7cef7d51f.
// See ../LICENSE and ../NOTICE. Retains triangle bounding box and signed-area
// barycentric coverage, z test and perspective-correct interpolation; removes
// Torch and packed integer depth tokens. Horizontal bands have disjoint writes.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <thread>
#include <vector>
#include <stdexcept>

namespace py = pybind11;
using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I64 = py::array_t<int64_t, py::array::c_style>;
// 投影后的顶点及齐次坐标倒数。
struct Vertex { double x,y,z,invw; bool front; };
// 三角面像素包围盒、原始索引与裁剪映射。
struct Triangle {
    std::array<Vertex,3> v;
    double inv_area;
    int xmin,xmax,ymin,ymax;
    int32_t id;
    size_t mapping = std::numeric_limits<size_t>::max();
};
using Mapping = std::array<std::array<double,3>,3>;
struct Prepared { std::vector<Triangle> triangles; std::vector<Mapping> mappings; };
struct ClipVertex { std::array<double,4> p; std::array<double,3> original; };

static double signed_area(const Vertex& a,const Vertex& b,const Vertex& c) {
    return (c.x-a.x)*(b.y-a.y)-(b.x-a.x)*(c.y-a.y);
}
static int lower_bound(double v,int limit) {
    return static_cast<int>(std::clamp(std::ceil(v-.5),0.0,double(limit)));
}
static int upper_bound(double v,int limit) {
    return static_cast<int>(std::clamp(std::floor(v-.5)+1.0,0.0,double(limit)));
}
// Sutherland-Hodgman homogeneous clipping for triangles crossing the camera.
// For ordinary positive-w triangles the original fast path is unchanged.
// Normalize a single triangle by a common factor before clipping; this
// preserves homogeneous geometry and avoids overflow in plane distances.
static size_t clip_polygon(std::array<ClipVertex,16>& polygon, size_t n) {
    std::array<ClipVertex,16> next{};
    for(int plane=0;plane<7 && n; ++plane) {
        auto distance=[plane](const ClipVertex& v) {
            if(plane==0) return v.p[3]-1e-12;
            const int axis=(plane-1)/2;
            return v.p[3]+((plane%2)?v.p[axis]:-v.p[axis]);
        };
        size_t count=0;
        auto append=[&](const ClipVertex& v) {
            if(count>=next.size()) throw std::runtime_error("clipping capacity exceeded");
            next[count++]=v;
        };
        auto prev=polygon[n-1]; double dp=distance(prev);
        for(size_t j=0;j<n;++j) {
            const auto& cur=polygon[j]; const double dc=distance(cur);
            if((dp>=0)!=(dc>=0)) {
                const double t=std::clamp(dp/(dp-dc),0.0,1.0);
                ClipVertex v{};
                for(size_t k=0;k<4;++k) v.p[k]=std::lerp(prev.p[k],cur.p[k],t);
                for(size_t k=0;k<3;++k) v.original[k]=std::lerp(prev.original[k],cur.original[k],t);
                if(plane==0) v.p[3]=1e-12;
                else v.p[(plane-1)/2]=(plane%2)?-v.p[3]:v.p[3];
                append(v);
            }
            if(dc>=0) append(cur);
            prev=cur; dp=dc;
        }
        polygon=next; n=count;
    }
    return n;
}
static Vertex project(const std::array<double,4>& p,int width,int height) {
    const double invw=1.0/p[3];
    const double x=p[0]/p[3], y=p[1]/p[3], z=p[2]/p[3];
    if(!std::isfinite(invw)||!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(z)||
       std::max({std::abs(x),std::abs(y),std::abs(z)})>1e100)
        throw py::value_error("unrepresentable perspective projection");
    return {(x*.5+.5)*(width-1)+.5,(y*.5+.5)*(height-1)+.5,z,invw,true};
}
// 校验输入、裁剪并生成可光栅化的三角面。
// Args: clip, faces, width, height。Returns: 投影三角面和重心映射。
static Prepared prepare(const F64& clip,const I64& faces,int width,int height) {
    if(clip.ndim()!=2||clip.shape(1)!=4) throw py::value_error("clip_vertices must have shape (N,4)");
    if(faces.ndim()!=2||faces.shape(1)!=3) throw py::value_error("faces must have shape (M,3)");
    if(faces.shape(0)>std::numeric_limits<int32_t>::max()) throw std::overflow_error("too many faces");
    if(reinterpret_cast<std::uintptr_t>(clip.data())%alignof(double) ||
       reinterpret_cast<std::uintptr_t>(faces.data())%alignof(int64_t))
        throw py::value_error("unaligned native input; use the public wrapper");
    std::vector<Vertex> vertices;
    vertices.reserve(static_cast<size_t>(clip.shape(0)));
    for(py::ssize_t i=0;i<clip.shape(0);++i) {
        const auto* p=clip.data()+4*i;
        for(int k=0;k<4;++k) if(!std::isfinite(p[k])) throw py::value_error("clip vertices must be finite");
        if(p[3]<=0) { vertices.push_back({0,0,0,0,false}); continue; }
        vertices.push_back(project({p[0],p[1],p[2],p[3]},width,height));
    }
    Prepared result;
    result.triangles.reserve(static_cast<size_t>(faces.shape(0)));
    auto add=[&](Triangle t,const Mapping* mapping) {
        const auto& [a,b,c]=t.v;
        const double area=signed_area(a,b,c);
        if(area==0.0) return;
        if(!std::isfinite(area)||!std::isfinite(1.0/area)) throw py::value_error("unrepresentable projected triangle");
        t.inv_area=1.0/area;
        t.xmin=lower_bound(std::min({a.x,b.x,c.x}),width);
        t.xmax=upper_bound(std::max({a.x,b.x,c.x}),width);
        t.ymin=lower_bound(std::min({a.y,b.y,c.y}),height);
        t.ymax=upper_bound(std::max({a.y,b.y,c.y}),height);
        if(t.xmin>=t.xmax||t.ymin>=t.ymax) return;
        if(mapping) {
            t.mapping=result.mappings.size();
            result.mappings.push_back(*mapping);
        }
        result.triangles.push_back(t);
    };
    for(py::ssize_t i=0;i<faces.shape(0);++i) {
        Triangle t{};
        std::array<size_t,3> ids{};
        int front=0;
        for(int k=0;k<3;++k) {
            const auto j=faces.data()[3*i+k];
            if(j<0||static_cast<uint64_t>(j)>=vertices.size()) throw py::value_error("face index out of range");
            ids[k]=static_cast<size_t>(j);
            t.v[k]=vertices[ids[k]];
            front+=t.v[k].front;
        }
        t.id=static_cast<int32_t>(i);
        if(front==0) continue;
        if(front==3) { add(t,nullptr); continue; }
        std::array<ClipVertex,16> poly{};
        double scale=0;
        for(size_t k=0;k<3;++k)
            for(size_t j=0;j<4;++j)
                scale=std::max(scale,std::abs(clip.data()[4*ids[k]+j]));
        if(scale==0) continue;
        for(size_t k=0;k<3;++k) {
            for(size_t j=0;j<4;++j) poly[k].p[j]=clip.data()[4*ids[k]+j]/scale;
            poly[k].original[k]=1;
        }
        const size_t n=clip_polygon(poly,3);
        for(size_t j=1;j+1<n;++j) {
            Triangle part{};
            part.id=t.id;
            const std::array<size_t,3> corners{0,j,j+1};
            Mapping mapping{};
            for(size_t k=0;k<3;++k) {
                part.v[k]=project(poly[corners[k]].p,width,height);
                mapping[k]=poly[corners[k]].original;
            }
            add(part,&mapping);
        }
    }
    return result;
}
static void render_band(const std::vector<Triangle>& ts,const std::vector<Mapping>& mappings,const std::vector<size_t>& ids,
                        int begin,int end,int width,int32_t* face,float* bary,double* depth) noexcept {
    for(size_t ti:ids) {
        const auto& t=ts[ti];
        const auto& [a,b,c]=t.v;
        const double scale=std::max({a.invw,b.invw,c.invw});
        const double wa=a.invw/scale,wb=b.invw/scale,wc=c.invw/scale;
        // Barycentric gradients, invariant within a triangle.
        const double dbdx=(c.y-a.y)*(-t.inv_area);
        const double dgdx=(b.y-a.y)*t.inv_area;
        for(int y=std::max(t.ymin,begin);y<std::min(t.ymax,end);++y) {
            const Vertex p{t.xmin+.5,y+.5,0,0,true};
            const double beta0=signed_area(a,p,c)*t.inv_area;
            const double gamma0=signed_area(a,b,p)*t.inv_area;
            for(int x=t.xmin;x<t.xmax;++x) {
                const double beta=beta0+dbdx*(x-t.xmin);
                const double gamma=gamma0+dgdx*(x-t.xmin);
                const double alpha=1.0-beta-gamma;
                constexpr double eps=1e-10;
                if(alpha < -eps || beta < -eps || gamma < -eps ||
                   alpha > 1+eps || beta > 1+eps || gamma > 1+eps) continue;
                const double aa=std::max(0.0,alpha),bb=std::max(0.0,beta),cc=std::max(0.0,gamma);
                const double total=aa+bb+cc;
                const double z=(aa*a.z+bb*b.z+cc*c.z)/total;
                if(z < -1.0-eps || z > 1.0+eps || !std::isfinite(z)) continue;
                const double d=std::clamp(z,-1.0,1.0)*.5+.5;
                const size_t pix=static_cast<size_t>(y)*static_cast<size_t>(width)+static_cast<size_t>(x);
                if(d>=depth[pix]) continue; // ascending face order breaks ties
                const double u=aa*wa,v=bb*wb,w=cc*wc,s=u+v+w;
                if(!(s>0.0)||!std::isfinite(s)) continue;
                depth[pix]=d; face[pix]=t.id;
                if(t.mapping==std::numeric_limits<size_t>::max()) {
                    bary[pix*3]=static_cast<float>(u/s);
                    bary[pix*3+1]=static_cast<float>(v/s);
                    bary[pix*3+2]=static_cast<float>(w/s);
                } else {
                    const auto& m=mappings[t.mapping];
                    for(size_t k=0;k<3;++k)
                        bary[pix*3+k]=static_cast<float>((u*m[0][k]+v*m[1][k]+w*m[2][k])/s);
                }
            }
        }
    }
}
// 光栅化入口，独立行带并行写入。
// Args: clip, faces, width, height, threads, max_pixels。
// Returns: 面索引、重心坐标与归一化深度。
static py::tuple rasterize(const F64& clip,const I64& faces,int width,int height,int threads,size_t max_pixels) {
    if(width<2||height<2) throw py::value_error("width and height must be >= 2");
    if(threads<0||threads>32) throw py::value_error("threads must be in [0,32]");
    const size_t w=static_cast<size_t>(width),h=static_cast<size_t>(height);
    if(w>max_pixels/h || w*h>static_cast<size_t>(std::numeric_limits<py::ssize_t>::max())/24)
        throw py::value_error("image exceeds pixel budget");
    const auto prepared=prepare(clip,faces,width,height);
    const auto& ts=prepared.triangles;
    const auto& mappings=prepared.mappings;
    py::array_t<int32_t> face({py::ssize_t(height),py::ssize_t(width)});
    py::array_t<float> bary({py::ssize_t(height),py::ssize_t(width),py::ssize_t(3)});
    py::array_t<double> depth({py::ssize_t(height),py::ssize_t(width)});
    auto* f=face.mutable_data(); auto* b=bary.mutable_data(); auto* d=depth.mutable_data();
    int nt=threads?threads:static_cast<int>(std::clamp(std::thread::hardware_concurrency(),1u,8u));
    nt=std::min(nt,height);
    if(ts.size()<128||w*h<65536) nt=1;
    {
        py::gil_scoped_release release;
        std::fill_n(f,w*h,int32_t(-1));
        std::fill_n(b,w*h*3,0.f);
        std::fill_n(d,w*h,std::numeric_limits<double>::infinity());
        // Bounded band lists, no atomic depth buffer, deterministic per-band order.
        std::vector<std::vector<size_t>> bins(static_cast<size_t>(nt));
        std::vector<int> boundaries(static_cast<size_t>(nt)+1);
        for(int i=0;i<=nt;++i)
            boundaries[i]=static_cast<int>(static_cast<int64_t>(height)*i/nt);
        for(size_t i=0;i<ts.size();++i) {
            for(int j=0;j<nt;++j)
                if(ts[i].ymin<boundaries[j+1]&&ts[i].ymax>boundaries[j])
                    bins[j].push_back(i);
        }
        if(nt==1) render_band(ts,mappings,bins[0],0,height,width,f,b,d);
        else {
            std::vector<std::jthread> workers;
            workers.reserve(static_cast<size_t>(nt));
            for(int j=0;j<nt;++j) workers.emplace_back([&,j]{
                render_band(ts,mappings,bins[j],boundaries[j],boundaries[j+1],width,f,b,d);
            });
        }
    }
    return py::make_tuple(face,bary,depth);
}
// 将二维连续属性按原始三角面重心坐标反投影，输出未归一化的顶点累积值。
// 直接遍历像素与三个顶点，不构建 (H*W,3,C) 临时数组。
using I32 = py::array_t<int32_t, py::array::c_style>;
using F32 = py::array_t<float, py::array::c_style>;
// Args: face_id, bary, faces, image, confidence, vertex_count, max_output_bytes, threads。
// Returns: float64 未归一化顶点属性和累积权重。
static py::tuple accumulate_pixels(const I32& face_id,const F32& bary,const I64& faces,
                                   const F32& image,const F32& confidence,
                                   py::ssize_t vertex_count,size_t max_output_bytes,int threads) {
    if(threads<0 || threads>32) throw py::value_error("threads must be in [0,32]");
    if(face_id.ndim()!=2 || bary.ndim()!=3 || bary.shape(0)!=face_id.shape(0) ||
       bary.shape(1)!=face_id.shape(1) || bary.shape(2)!=3)
        throw py::value_error("invalid raster result shape");
    if(faces.ndim()!=2 || faces.shape(1)!=3 || vertex_count<0)
        throw py::value_error("invalid faces or vertex count");
    if(image.ndim()!=3 || image.shape(0)!=face_id.shape(0) ||
       image.shape(1)!=face_id.shape(1) || image.shape(2)<=0)
        throw py::value_error("image must have shape (H,W,C)");
    if(confidence.ndim()!=2 || confidence.shape(0)!=face_id.shape(0) ||
       confidence.shape(1)!=face_id.shape(1))
        throw py::value_error("confidence must have shape (H,W)");
    if(reinterpret_cast<std::uintptr_t>(face_id.data())%alignof(int32_t) ||
       reinterpret_cast<std::uintptr_t>(bary.data())%alignof(float) ||
       reinterpret_cast<std::uintptr_t>(faces.data())%alignof(int64_t) ||
       reinterpret_cast<std::uintptr_t>(image.data())%alignof(float) ||
       reinterpret_cast<std::uintptr_t>(confidence.data())%alignof(float))
        throw py::value_error("unaligned native input");
    const size_t n=static_cast<size_t>(vertex_count), c=static_cast<size_t>(image.shape(2));
    const size_t limit=std::min(max_output_bytes,static_cast<size_t>(std::numeric_limits<py::ssize_t>::max()));
    if(c>=limit/sizeof(double) || n>limit/sizeof(double)/(c+1))
        throw py::value_error("vertex accumulation exceeds byte budget");
    const auto* ids=face_id.data(); const auto* b=bary.data(); const auto* f=faces.data();
    const auto* values=image.data(); const auto* conf=confidence.data();
    const size_t pixels=static_cast<size_t>(face_id.size());
    const size_t nf=static_cast<size_t>(faces.shape(0));
    // 低维属性继续使用单遍串行快速路径；高维按通道分片。
    // 每个工作线程独占每个顶点的通道区间，不复制 N*C 累积数组。
    const unsigned hw=std::max(1u,std::thread::hardware_concurrency());
    size_t nt=threads?static_cast<size_t>(threads):
        ((c>=128 && pixels>=65536)?std::min(4u,hw):1u);
    nt=std::max(size_t(1),std::min(nt,c/32));
    py::array_t<double> sums({vertex_count,image.shape(2)});
    py::array_t<double> weights(vertex_count);
    auto* s=sums.mutable_data(); auto* w=weights.mutable_data();
    {
        // 输入只读；调用者不得同时修改其底层缓冲区。
        py::gil_scoped_release release;
        for(size_t i=0;i<nf*3;++i)
            if(f[i]<0 || static_cast<uint64_t>(f[i])>=n)
                throw std::invalid_argument("face vertex index out of range");
        std::fill_n(s,n*c,0.0);
        std::fill_n(w,n,0.0);
        for(size_t p=0;p<pixels;++p) {
            const int32_t face=ids[p];
            if(face==-1) continue;
            if(face<0 || static_cast<size_t>(face)>=nf)
                throw std::invalid_argument("raster face index out of range");
            const double certainty=conf[p];
            if(!std::isfinite(certainty) || certainty<0)
                throw std::invalid_argument("foreground confidence must be finite and nonnegative");
            if(certainty==0) continue;
            double total=0;
            for(size_t k=0;k<3;++k) {
                const double weight=b[p*3+k];
                if(!std::isfinite(weight) || weight<0 || weight>1)
                    throw std::invalid_argument("invalid barycentric weight");
                total+=weight;
            }
            if(std::abs(total-1.0)>1e-5)
                throw std::invalid_argument("barycentric weights must sum to one");
            const auto* src=values+p*c;
            for(size_t j=0;j<c;++j)
                if(!std::isfinite(src[j])) throw std::invalid_argument("foreground attributes must be finite");
            for(size_t k=0;k<3;++k) {
                const double weight=certainty*b[p*3+k]/total;
                if(weight==0) continue;
                const auto raw=f[static_cast<size_t>(face)*3+k];
                if(raw<0 || static_cast<uint64_t>(raw)>=n)
                    throw std::invalid_argument("face vertex index out of range");
                const size_t vertex=static_cast<size_t>(raw);
                w[vertex]+=weight;
                if(nt==1) {
                    auto* dst=s+vertex*c;
                    for(size_t j=0;j<c;++j) dst[j]+=weight*src[j];
                }
            }
        }
        if(nt>1) {
            // 第一遍已验证全部参与计算的索引、置信度、重心坐标和属性。
            // 工作线程只读取输入，写入互不重叠的通道；像素遍历顺序不变。
            // 不在工作线程中访问 Python 对象或分配临时大数组。
            std::vector<std::jthread> workers;
            workers.reserve(nt);
            for(size_t t=0;t<nt;++t) {
                const size_t begin=(c/nt)*t+std::min(t,c%nt);
                const size_t end=begin+c/nt+(t<c%nt?1:0);
                workers.emplace_back([=]() noexcept {
                    for(size_t p=0;p<pixels;++p) {
                        const int32_t face=ids[p];
                        if(face==-1 || conf[p]==0) continue;
                        const double total=double(b[p*3])+double(b[p*3+1])+double(b[p*3+2]);
                        const auto* src=values+p*c;
                        for(size_t k=0;k<3;++k) {
                            const double weight=double(conf[p])*b[p*3+k]/total;
                            if(weight==0) continue;
                            const size_t vertex=static_cast<size_t>(f[static_cast<size_t>(face)*3+k]);
                            auto* dst=s+vertex*c;
                            for(size_t j=begin;j<end;++j) dst[j]+=weight*src[j];
                        }
                    }
                });
            }
        }
    }
    return py::make_tuple(sums,weights);
}
PYBIND11_MODULE(_rasterizer,m) {
    m.doc() = "CPU 光栅化及像素属性反投影原生模块。";
    m.def("accumulate_pixels",&accumulate_pixels,py::arg("face_id").noconvert(),
        py::arg("barycentric").noconvert(),py::arg("faces").noconvert(),
        py::arg("image").noconvert(),py::arg("confidence").noconvert(),
        py::arg("vertex_count"),py::arg("max_output_bytes")=1073741824,py::arg("threads")=0,
        "按重心坐标和置信度累积顶点连续属性与权重。");
    m.def("rasterize",&rasterize,py::arg("clip_vertices"),py::arg("faces").noconvert(),
        py::arg("width"),py::arg("height"),py::arg("threads")=0,py::arg("max_pixels")=16777216,
        "将齐次裁剪空间三角面光栅化，返回面索引、重心坐标与深度。");
}
