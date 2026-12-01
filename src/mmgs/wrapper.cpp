// MMGS 曲面重网格化绑定，源于 mmgpy 的内存接口适配。
// 重网格化由官方 MMG 实现。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <mmg/mmgs/libmmgs.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>
namespace py=pybind11;
#include "mmgpy_options.hpp"
using Real=py::array_t<double,py::array::c_style>;
using Ids=py::array_t<std::int64_t,py::array::c_style>;
using Index=MMG5_int;

// 将原生失败状态转换为异常。
//
// Args:
//     ok: 原生操作是否成功。
//     msg: 错误信息。
//
// Raises:
//     std::runtime_error: 原生操作失败时。
static void check(bool ok,const char* msg) {
    if(!ok) throw std::runtime_error(msg);
}
// 独占管理 MMGS 网格和度量场资源。
//
// Notes:
//     禁止复制，析构时统一释放。
struct MeshOwner {
    MMG5_pMesh mesh=nullptr;
    MMG5_pSol met=nullptr;
    // 构造尚未初始化的资源所有者。
    MeshOwner()=default;
    // 禁止复制资源所有者。
    MeshOwner(const MeshOwner&)=delete;
    // 禁止复制赋值，防止重复释放。
    MeshOwner& operator=(const MeshOwner&)=delete;
    // 释放已创建的 MMGS 网格和度量场。
    ~MeshOwner() {
        if(mesh||met) MMGS_Free_all(MMG5_ARG_start,MMG5_ARG_ppMesh,&mesh,
                                  MMG5_ARG_ppMet,&met,MMG5_ARG_end);
    }
    // 初始化网格和度量场。
    //
    // Raises:
    //     std::runtime_error: 原生操作失败时。
    void init() {
        check(MMGS_Init_mesh(MMG5_ARG_start,MMG5_ARG_ppMesh,&mesh,
              MMG5_ARG_ppMet,&met,MMG5_ARG_end)&&mesh&&met,"MMGS initialization failed");
    }
};
// 验证零基顶点索引并转换成 MMGS 一基索引。
//
// Args:
//     i: 零基索引。
//     n: 顶点数。
//
// Returns:
//     MMGS 一基索引。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
static Index index(std::int64_t i,py::ssize_t n) {
    if(i<0||i>=n) throw py::value_error("Index outside vertex range");
    return static_cast<Index>(i+1);
}
// 验证标量尺寸或正定张量度量。
//
// Args:
//     a: 空数组、(N,) 标量或 (N, 6) 张量。
//     n: 顶点数。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
//
// Notes:
//     使用缩放后的 Cholesky 条件检查正定性。
static void validate_metric(const Real& a,py::ssize_t n) {
    if(a.ndim()==1&&a.size()==0) return;
    if(a.ndim()==1&&a.shape(0)==n) {
        for(py::ssize_t i=0;i<n;++i)
            if(!std::isfinite(a.data()[i])||a.data()[i]<=0||a.data()[i]>1e100)
                throw py::value_error("Metric sizes must be positive and finite");
        return;
    }
    if(a.ndim()!=2||a.shape(0)!=n||a.shape(1)!=6)
        throw py::value_error("Metric must be (N,) or (N,6)");
    for(py::ssize_t i=0;i<n;++i) {
        const double* p=a.data()+6*i;
        double scale=0;
        for(int j=0;j<6;++j) {
            if(!std::isfinite(p[j])||std::abs(p[j])>1e100)
                throw py::value_error("Invalid metric tensor");
            scale=std::max(scale,std::abs(p[j]));
        }
        if(!(scale>0)) throw py::value_error("Metric must be positive definite");
        double x=p[0]/scale,y=p[1]/scale,z=p[2]/scale,d=p[3]/scale,e=p[4]/scale,f=p[5]/scale;
        if(!(x>0)) throw py::value_error("Metric must be positive definite");
        double d2=d-y*y/x,e2=e-y*z/x;
        if(!(d2>0)||!(f-z*z/x-e2*e2/d2>0))
            throw py::value_error("Metric must be positive definite");
    }
}
// 调用 MMGS 执行保特征三角曲面重网格化。
//
// Args:
//     vertices: 连续 (N, 3) float64 顶点。
//     faces: 连续 (M, 3) int64 零基面。
//     fixed: 必保顶点索引。
//     features: 锐边索引对。
//     required: 必保边索引对。
//     metric: 空数组、标量尺寸或正定张量。
//     options: 原生 MMGS 参数字典。
//
// Returns:
//     独立顶点和零基面数组。
//
// Raises:
//     py::value_error: 输入形状、索引或参数无效时。
//     std::runtime_error: 原生操作失败时。
//
// Notes:
//     原生调用保留 GIL，不承担自相交修复。
static py::tuple remesh(const Real& vertices,const Ids& faces,const Ids& fixed,
        const Ids& features,const Ids& required,const Real& metric,const py::dict& options) {
    static_assert(sizeof(Index)==4);
    if(vertices.ndim()!=2||vertices.shape(1)!=3||vertices.shape(0)<3||
       vertices.shape(0)>1000000||faces.ndim()!=2||faces.shape(1)!=3||
       faces.shape(0)<1||faces.shape(0)>3000000)
        throw py::value_error("Expected nonempty (N,3) vertices and (M,3) faces within budget");
    const auto n=vertices.shape(0),m=faces.shape(0);
    std::vector<double> v(vertices.data(),vertices.data()+vertices.size());
    for(double x:v) if(!std::isfinite(x)||std::abs(x)>1e100)
        throw py::value_error("Invalid vertex coordinates");
    std::vector<Index> f(faces.size());
    for(py::ssize_t i=0;i<faces.size();++i) f[i]=index(faces.data()[i],n);
    for(py::ssize_t i=0;i<m;++i)
        if(f[3*i]==f[3*i+1]||f[3*i]==f[3*i+2]||f[3*i+1]==f[3*i+2])
            throw py::value_error("Repeated triangle vertex index");
    if(fixed.ndim()!=1||fixed.size()>n) throw py::value_error("Invalid fixed vertices");
    for(py::ssize_t i=0;i<fixed.size();++i) (void)index(fixed.data()[i],n);
    // 记录约束边的锐边、必保边与存在状态。
    struct Flag {bool ridge=false,required=false,found=false;};
    std::map<std::pair<Index,Index>,Flag> marked;
    auto add_edges=[&](const Ids& a,bool req) {
        if(a.ndim()!=2||a.shape(1)!=2||a.shape(0)>3*m)
            throw py::value_error("Constraint edges must be (E,2)");
        for(py::ssize_t i=0;i<a.shape(0);++i) {
            Index x=index(a.data()[2*i],n),y=index(a.data()[2*i+1],n);
            if(x==y) throw py::value_error("Invalid constraint edge");
            auto& flag=marked[{std::min(x,y),std::max(x,y)}];
            if(req) flag.required=true; else flag.ridge=true;
        }
    };
    add_edges(features,false);add_edges(required,true);
    if(!marked.empty()) {
        for(py::ssize_t i=0;i<m;++i) for(int j=0;j<3;++j) {
            Index a=f[3*i+j],b=f[3*i+(j+1)%3];
            auto it=marked.find({std::min(a,b),std::max(a,b)});
            if(it!=marked.end()) it->second.found=true;
        }
        for(const auto& item:marked) if(!item.second.found)
            throw py::value_error("Constraint edge is not an input mesh edge");
    }
    validate_metric(metric,n);
    if(options.contains("hmin")&&options.contains("hmax")&&
       py::cast<double>(options["hmin"])>py::cast<double>(options["hmax"]))
        throw py::value_error("hmin must not exceed hmax");
    if(metric.size()&&options.contains("hsiz"))
        throw py::value_error("hsiz and explicit metric are mutually exclusive");
    MeshOwner owner;owner.init();
    auto mesh=owner.mesh;auto met=owner.met;
    // Keep the GIL: upstream MMG shares native function pointers and static state.
    py::dict pre;pre["verbose"]=-1;
    if(options.contains("mem")) pre["mem"]=options["mem"]; else pre["mem"]=512;
    set_mesh_options_surface(mesh,met,pre);
    check(MMGS_Set_meshSize(mesh,static_cast<Index>(n),static_cast<Index>(m),
          static_cast<Index>(marked.size())),"MMGS mesh allocation failed");
    check(MMGS_Set_vertices(mesh,v.data(),nullptr),"MMGS vertex loading failed");
    check(MMGS_Set_triangles(mesh,f.data(),nullptr),"MMGS triangle loading failed");
    Index ei=1;
    for(const auto& [edge,flag]:marked) {
        check(MMGS_Set_edge(mesh,edge.first,edge.second,0,ei),"MMGS edge loading failed");
        if(flag.ridge) check(MMGS_Set_ridge(mesh,ei),"MMGS ridge marking failed");
        if(flag.required) check(MMGS_Set_requiredEdge(mesh,ei),"MMGS required edge marking failed");
        ++ei;
    }
    for(py::ssize_t i=0;i<fixed.size();++i)
        check(MMGS_Set_requiredVertex(mesh,index(fixed.data()[i],n)),"MMGS fixed vertex marking failed");
    if(metric.size()) {
        bool tensor=metric.ndim()==2;
        check(MMGS_Set_solSize(mesh,met,MMG5_Vertex,static_cast<Index>(n),
              tensor?MMG5_Tensor:MMG5_Scalar),"MMGS metric allocation failed");
        std::vector<double> data(metric.data(),metric.data()+metric.size());
        check(tensor?MMGS_Set_tensorSols(met,data.data()):MMGS_Set_scalarSols(met,data.data()),
              "MMGS metric loading failed");
    }
    py::dict remaining;
    for(auto item:options) {
        std::string key=py::str(item.first);
        if(key!="mem"&&key!="verbose") remaining[item.first]=item.second;
    }
    set_mesh_options_surface(mesh,met,remaining);
    int status=MMGS_mmgslib(mesh,met);
    if(status!=MMG5_SUCCESS) throw std::runtime_error("MMGS remeshing failed (code "+std::to_string(status)+")");
    Index np=0,nt=0,na=0;
    check(MMGS_Get_meshSize(mesh,&np,&nt,&na)&&np>0&&nt>0,"Invalid MMGS output size");
    py::array_t<double> outv({static_cast<py::ssize_t>(np),py::ssize_t(3)});
    py::array_t<Index> outf({static_cast<py::ssize_t>(nt),py::ssize_t(3)});
    check(MMGS_Get_vertices(mesh,outv.mutable_data(),nullptr,nullptr,nullptr),"MMGS vertex export failed");
    check(MMGS_Get_triangles(mesh,outf.mutable_data(),nullptr,nullptr),"MMGS triangle export failed");
    for(py::ssize_t i=0;i<outv.size();++i)
        if(!std::isfinite(outv.data()[i])) throw std::runtime_error("Nonfinite MMGS output");
    for(py::ssize_t i=0;i<outf.size();++i) {
        auto& id=outf.mutable_data()[i];
        if(id<1||id>np) throw std::runtime_error("Invalid MMGS output index");
        --id;
    }
    for(py::ssize_t i=0;i<outf.size();i+=3)
        if(outf.data()[i]==outf.data()[i+1]||outf.data()[i]==outf.data()[i+2]||
           outf.data()[i+1]==outf.data()[i+2])
            throw std::runtime_error("Repeated vertex in MMGS output triangle");
    return py::make_tuple(outv,outf);
}
PYBIND11_MODULE(_mmgs,m) {
    m.doc()="MMGS 5.8.0 三角曲面重网格化。";
    m.def("remesh",&remesh,py::arg("vertices").noconvert(),py::arg("faces").noconvert(),
          py::arg("fixed").noconvert(),py::arg("features").noconvert(),
          py::arg("required").noconvert(),py::arg("metric").noconvert(),py::arg("options"), R"doc(调用 MMGS 执行保特征三角曲面重网格化。

Args:
    vertices: 连续 (N, 3) float64 顶点。
    faces: 连续 (M, 3) int64 零基面。
    fixed: 必保顶点索引。
    features: 锐边索引对。
    required: 必保边索引对。
    metric: 空数组、标量尺寸或正定张量。
    options: 原生 MMGS 参数字典。

Returns:
    独立顶点和零基面数组。

Raises:
    ValueError: 输入形状、索引或参数无效时。
    RuntimeError: 原生操作失败时。

Notes:
    原生调用保留 GIL，不承担自相交修复。)doc");
}
