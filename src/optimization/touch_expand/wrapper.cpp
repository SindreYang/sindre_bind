// TouchExpand 三维窄带图割原生绑定，支持完整图比较。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "TouchExpand.h"
namespace py=pybind11;
using Arr=py::array_t<short,py::array::c_style>;
using Seed=py::array_t<unsigned char,py::array::c_style>;
// 执行三维窄带或完整图割并计算原始能量。
//
// Args:
//     t: 连续三维 int16 端点代价，正值倾向 1。
//     seed: 连续三维 uint8 二值种子。
//     smooth: 非负平滑代价。
//     neigh: 6、14、18 或 26 邻域。
//     dilation: 1 至 100 扩张步长。
//     full: 是否激活完整网格。
//
// Returns:
//     标签、原始割能量和活跃节点数。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//
// Notes:
//     求解阶段释放 GIL；源标签为 1。
static py::tuple solve(const Arr& t,const Seed& seed,double smooth,int neigh,int dilation,bool full){
    if(t.ndim()!=3||t.size()<1||t.size()>10000000||seed.ndim()!=3||seed.size()<1||
       !std::isfinite(smooth)||smooth<0||smooth>32767||dilation<1||dilation>100||
       (neigh!=6&&neigh!=14&&neigh!=18&&neigh!=26))
        throw std::invalid_argument("Invalid TouchExpand volume or controls");
    int dims[3],coarse[3];
    std::vector<py::ssize_t> shape;
    for(int i=0;i<3;++i){
        if(t.shape(i)<1||t.shape(i)>32767||seed.shape(i)<1||seed.shape(i)>t.shape(i))throw std::invalid_argument("Invalid grid dimensions");
        dims[2-i]=static_cast<int>(t.shape(i));coarse[2-i]=static_cast<int>(seed.shape(i));shape.push_back(t.shape(i));
    }
    std::vector<short> costs(t.data(),t.data()+t.size());
    std::vector<unsigned char> initial(seed.data(),seed.data()+seed.size());
    for(auto v:initial)if(v>1)throw std::invalid_argument("Seed must be binary");
    py::array_t<unsigned char> labels(shape);auto* output=labels.mutable_data();
    int active;
    {
        py::gil_scoped_release release;
        TouchExpand solver(dims,static_cast<NEIGHBORHOOD>(neigh),smooth,costs.data());
        if(full)solver.InitializeFull();
        else solver.InitializeSegm(coarse,initial.data());
        solver.MaxFlow(dilation,nullptr);
        solver.GetResult(output);active=solver.GetBandSize();
    }
    // Full original nonnegative unary + symmetric edge cut energy, not the
    // internal signed active-band flow (which has different constants).
    long long energy=0;
    for(size_t i=0;i<costs.size();++i)energy+=output[i]?std::max(0,-static_cast<int>(costs[i])):std::max(0,static_cast<int>(costs[i]));
    for(int dz=-1;dz<=1;++dz)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
        if(dz<0||(dz==0&&dy<0)||(dz==0&&dy==0&&dx<=0))continue;
        int sq=dx*dx+dy*dy+dz*dz;
        if((sq==2&&neigh!=18&&neigh!=26)||(sq==3&&neigh!=14&&neigh!=26))continue;
        long long weight=static_cast<long long>((1.0/std::sqrt(static_cast<double>(sq)))*smooth);
        for(int z=0;z<dims[2];++z)for(int y=0;y<dims[1];++y)for(int x=0;x<dims[0];++x){
            int a=x+dx,b=y+dy,c=z+dz;
            if(a<0||a>=dims[0]||b<0||b>=dims[1]||c<0||c>=dims[2])continue;
            size_t i=x+static_cast<size_t>(dims[0])*(y+static_cast<size_t>(dims[1])*z);
            size_t j=a+static_cast<size_t>(dims[0])*(b+static_cast<size_t>(dims[1])*c);
            if(output[i]!=output[j])energy+=weight;
        }
    }
    return py::make_tuple(labels,energy,active);
}
PYBIND11_MODULE(_touch_expand,m){
    m.doc()="TouchExpand 三维窄带图割原生绑定，支持完整图比较。";
    m.def("solve",&solve, py::arg("t"), py::arg("seed"), py::arg("smooth"), py::arg("neigh"), py::arg("dilation"), py::arg("full"), R"doc(执行三维窄带或完整图割并计算原始能量。

Args:
    t: 连续三维 int16 端点代价，正值倾向 1。
    seed: 连续三维 uint8 二值种子。
    smooth: 非负平滑代价。
    neigh: 6、14、18 或 26 邻域。
    dilation: 1 至 100 扩张步长。
    full: 是否激活完整网格。

Returns:
    标签、原始割能量和活跃节点数。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。

Notes:
    求解阶段释放 GIL；源标签为 1。)doc");}
