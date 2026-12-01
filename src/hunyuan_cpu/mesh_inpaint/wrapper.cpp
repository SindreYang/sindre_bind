// Modified from Tencent Hunyuan3D-2.1 mesh_inpaint_processor.cpp, blob 25678713d95eb185b39a0fc6a3c88910e61f32bf.
// See ../LICENSE and ../NOTICE. The upstream forward propagation is retained,
// with undirected deduplicated adjacency, layer-synchronous weights, and flat storage.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using I64 = py::array_t<int64_t, py::array::c_style>;
using U8 = py::array_t<uint8_t, py::array::c_style>;
using Id = uint32_t;

template<class T> static void aligned(const T* p) {
    if (reinterpret_cast<std::uintptr_t>(p)%alignof(T))
        throw py::value_error("unaligned native input; use the public wrapper");
}
struct Edge { Id v; double weight; };
struct Graph {
    std::vector<size_t> offsets;
    std::vector<Edge> edges;
};

static void matrix(const py::array& a, py::ssize_t cols, const char* name) {
    if (a.ndim() != 2 || a.shape(1) != cols)
        throw py::value_error(std::string(name) + " has invalid shape");
}
static Graph build_graph(const F32& positions, const I64& faces) {
    matrix(positions, 3, "positions");
    matrix(faces, 3, "faces");
    const auto n = static_cast<size_t>(positions.shape(0));
    if (n > std::numeric_limits<Id>::max())
        throw std::overflow_error("too many vertices");
    const auto* p = positions.data();
    aligned(p); aligned(faces.data());
    for (py::ssize_t i = 0; i < positions.size(); ++i)
        if (!std::isfinite(p[i])) throw py::value_error("positions must be finite");
    std::vector<std::pair<Id,Id>> pairs;
    const auto nf = static_cast<size_t>(faces.shape(0));
    if (nf > pairs.max_size()/6) throw std::overflow_error("edge count overflow");
    pairs.reserve(nf*6);
    const auto* f = faces.data();
    for (size_t i = 0; i < nf; ++i) {
        Id ids[3];
        for (size_t k = 0; k < 3; ++k) {
            const auto index = f[3*i+k];
            if (index < 0 || static_cast<uint64_t>(index) >= n)
                throw py::value_error("face index out of range");
            ids[k] = static_cast<Id>(index);
        }
        for (size_t k = 0; k < 3; ++k) {
            const auto a=ids[k];
            const auto b=ids[(k+1)%3];
            if (a != b) { pairs.emplace_back(a,b); pairs.emplace_back(b,a); }
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    Graph g;
    g.offsets.assign(n+1,0);
    g.edges.reserve(pairs.size());
    for (auto [a,b] : pairs) {
        const size_t i=static_cast<size_t>(a)*3, j=static_cast<size_t>(b)*3;
        const double dx=double(p[i])-p[j], dy=double(p[i+1])-p[j+1], dz=double(p[i+2])-p[j+2];
        const double w=1.0/std::max(dx*dx+dy*dy+dz*dz, 1e-8);
        ++g.offsets[static_cast<size_t>(a)+1];
        g.edges.push_back({b,w});
    }
    for (size_t i=1; i<g.offsets.size(); ++i) g.offsets[i]+=g.offsets[i-1];
    return g;
}

// Mask: 0 unresolved, 1 original sample, 2 propagated sample.
// Every vertex is enqueued at most once; disconnected unseeded components stay unresolved.
static void forward(const Graph& g, float* values, uint8_t* mask, size_t n, size_t channels) {
    std::vector<int64_t> layer(n,-1);
    std::vector<Id> active, pending;
    for (size_t i=0;i<n;++i) if(mask[i]) { layer[i]=0; active.push_back(static_cast<Id>(i)); }
    std::vector<double> sum(channels);
    int64_t depth=0;
    while(!active.empty()) {
        pending.clear();
        for (const auto a : active) {
            for (size_t e=g.offsets[a];e<g.offsets[static_cast<size_t>(a)+1];++e) {
                const auto b=g.edges[e].v;
                if(layer[b]<0) { layer[b]=depth+1; pending.push_back(b); }
            }
        }
        for (const auto b : pending) {
            std::fill(sum.begin(),sum.end(),0.0);
            double weight=0.0;
            for(size_t e=g.offsets[b];e<g.offsets[static_cast<size_t>(b)+1];++e) {
                const auto [a,w]=g.edges[e];
                if(layer[a]!=depth) continue;
                const auto base=static_cast<size_t>(a)*channels;
                for(size_t c=0;c<channels;++c) sum[c]+=double(values[base+c])*w;
                weight+=w;
            }
            if (!(weight>0.0)) throw std::runtime_error("invalid propagation weights");
            const auto base=static_cast<size_t>(b)*channels;
            for(size_t c=0;c<channels;++c) values[base+c]=static_cast<float>(sum[c]/weight);
            mask[b]=2;
        }
        active.swap(pending);
        ++depth;
    }
}
static void smooth(const Graph& g, float* values, const uint8_t* mask, size_t n,
                   size_t channels, unsigned iterations) {
    if (!iterations) return;
    std::vector<float> next(values,values+n*channels);
    std::vector<double> sum(channels);
    for(unsigned k=0;k<iterations;++k) {
        for(size_t b=0;b<n;++b) if(mask[b]==2) {
            std::fill(sum.begin(),sum.end(),0.0);
            double weight=0.0;
            for(size_t e=g.offsets[b];e<g.offsets[b+1];++e) {
                const auto [a,w]=g.edges[e];
                if(!mask[a]) continue;
                const auto base=static_cast<size_t>(a)*channels;
                for(size_t c=0;c<channels;++c) sum[c]+=double(values[base+c])*w;
                weight+=w;
            }
            if(weight>0.0)
                for(size_t c=0;c<channels;++c) next[b*channels+c]=static_cast<float>(sum[c]/weight);
        }
        std::copy(next.begin(),next.end(),values);
    }
}
static py::tuple inpaint(const F32& positions, const I64& faces, const F32& attributes,
                         const U8& known, unsigned smooth_iterations) {
    matrix(positions,3,"positions");
    if(attributes.ndim()!=2 || attributes.shape(0)!=positions.shape(0) || attributes.shape(1)<=0)
        throw py::value_error("attributes must be (N,C) with C > 0");
    if(known.ndim()!=1 || known.shape(0)!=positions.shape(0))
        throw py::value_error("known must be (N,)");
    if(smooth_iterations>1000) throw py::value_error("smooth_iterations exceeds 1000");
    auto n=static_cast<size_t>(positions.shape(0)), c=static_cast<size_t>(attributes.shape(1));
    aligned(attributes.data()); aligned(known.data());
    Graph g=build_graph(positions,faces);
    py::array_t<float> out({positions.shape(0),attributes.shape(1)});
    py::array_t<uint8_t> mask(positions.shape(0));
    auto* v=out.mutable_data();
    auto* m=mask.mutable_data();
    for(size_t i=0;i<n;++i) {
        m[i]=known.data()[i] ? 1 : 0;
        for(size_t j=0;j<c;++j) {
            const float value=m[i] ? attributes.data()[i*c+j] : 0.0f;
            if (!std::isfinite(value)) throw py::value_error("known attributes must be finite");
            v[i*c+j]=value;
        }
    }
    {
        py::gil_scoped_release release;
        forward(g,v,m,n,c);
        if(n) smooth(g,v,m,n,c,smooth_iterations);
    }
    return py::make_tuple(out,mask);
}

// Texture mapping: sample UV corners, average multiple known seam samples,
// then fill only previously unknown texels at UV corners.
static py::tuple from_texture(const F32& texture, const U8& known, const F32& positions,
                              const F32& uv, const I64& faces, const I64& uv_faces,
                              unsigned smooth_iterations, bool return_texture) {
    matrix(positions,3,"positions"); matrix(uv,2,"uv");
    matrix(faces,3,"faces"); matrix(uv_faces,3,"uv_faces");
    if(faces.shape(0)!=uv_faces.shape(0)) throw py::value_error("face counts must match");
    if(texture.ndim()!=3 || texture.shape(0)<=0 || texture.shape(1)<=0 || texture.shape(2)<=0)
        throw py::value_error("texture must be nonempty (H,W,C)");
    if(known.ndim()!=2 || known.shape(0)!=texture.shape(0) || known.shape(1)!=texture.shape(1))
        throw py::value_error("mask must match texture height and width");
    if(smooth_iterations>1000) throw py::value_error("smooth_iterations exceeds 1000");
    const auto n=static_cast<size_t>(positions.shape(0));
    const auto h=static_cast<size_t>(texture.shape(0)), w=static_cast<size_t>(texture.shape(1));
    const auto c=static_cast<size_t>(texture.shape(2));
    if(n && c>static_cast<size_t>(std::numeric_limits<py::ssize_t>::max())/n)
        throw std::overflow_error("attribute size overflow");
    aligned(texture.data()); aligned(known.data()); aligned(uv.data()); aligned(uv_faces.data());
    Graph g=build_graph(positions,faces);
    std::vector<size_t> pixels(static_cast<size_t>(uv.shape(0)));
    for(size_t i=0;i<pixels.size();++i) {
        const double u=uv.data()[2*i], v=uv.data()[2*i+1];
        if(!std::isfinite(u)||!std::isfinite(v)||u<0||u>1||v<0||v>1)
            throw py::value_error("UV coordinates must be finite and in [0,1]");
        const auto x=static_cast<size_t>(std::round(u*double(w-1)));
        const auto y=static_cast<size_t>(std::round((1.0-v)*double(h-1)));
        pixels[i]=y*w+x;
    }
    std::vector<double> sum(n*c,0.0);
    std::vector<size_t> count(n,0);
    std::vector<std::pair<size_t,size_t>> corners;
    corners.reserve(static_cast<size_t>(faces.size()));
    for(py::ssize_t i=0;i<faces.size();++i) {
        const auto ui=uv_faces.data()[i];
        if(ui<0||static_cast<uint64_t>(ui)>=pixels.size()) throw py::value_error("UV face index out of range");
        const auto vi=faces.data()[i];
        if(vi<0||static_cast<uint64_t>(vi)>=n) throw py::value_error("face index out of range");
        corners.emplace_back(static_cast<size_t>(vi),pixels[static_cast<size_t>(ui)]);
    }
    std::sort(corners.begin(),corners.end());
    corners.erase(std::unique(corners.begin(),corners.end()),corners.end());
    for(auto [v,p]:corners) if(known.data()[p]) {
        ++count[v];
        for(size_t j=0;j<c;++j) {
            const auto val=texture.data()[p*c+j];
            if(!std::isfinite(val)) throw py::value_error("known texture samples must be finite");
            sum[v*c+j]+=val;
        }
    }
    py::array_t<float> out({positions.shape(0),texture.shape(2)});
    py::array_t<uint8_t> mask(positions.shape(0));
    auto* values=out.mutable_data(); auto* flags=mask.mutable_data();
    for(size_t i=0;i<n;++i) {
        flags[i]=count[i]?1:0;
        for(size_t j=0;j<c;++j) values[i*c+j]=count[i]?static_cast<float>(sum[i*c+j]/double(count[i])):0.f;
    }
    {
        py::gil_scoped_release release;
        forward(g,values,flags,n,c);
        if(n) smooth(g,values,flags,n,c,smooth_iterations);
    }
    if(!return_texture) return py::make_tuple(out,mask);
    py::array_t<float> tex({texture.shape(0),texture.shape(1),texture.shape(2)});
    py::array_t<uint8_t> texmask({known.shape(0),known.shape(1)});
    auto* t=tex.mutable_data(); auto* tm=texmask.mutable_data();
    std::copy_n(texture.data(),texture.size(),t);
    std::copy_n(known.data(),known.size(),tm);
    // For overlapping UVs choose the smallest vertex index deterministically.
    for(auto [v,p]:corners) if(flags[v] && !tm[p]) {
        std::copy_n(values+v*c,c,t+p*c); tm[p]=255;
    }
    return py::make_tuple(tex,texmask);
}
PYBIND11_MODULE(_mesh_inpaint,m) {
    m.def("inpaint", &inpaint, py::arg("positions"),py::arg("faces").noconvert(),
          py::arg("attributes"),py::arg("known").noconvert(),py::arg("smooth_iterations")=0);
    m.def("from_texture",&from_texture,py::arg("texture"),py::arg("known").noconvert(),
          py::arg("positions"),py::arg("uv"),py::arg("faces").noconvert(),py::arg("uv_faces").noconvert(),
          py::arg("smooth_iterations")=0,py::arg("return_texture")=true);
}
