// 实验性 RegionPushRelabel 规则网格最大流绑定。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <iostream>
#include "RegionPushRelabel.h"

namespace py=pybind11;
using Capacity=long long;
using Arr=py::array_t<Capacity,py::array::c_style>;
using Grid2=Array<Arc<0,0,Offsets<1,0>>,Arc<0,0,Offsets<-1,0>>,
                  Arc<0,0,Offsets<0,1>>,Arc<0,0,Offsets<0,-1>>>;
using Grid3=Array<Arc<0,0,Offsets<1,0,0>>,Arc<0,0,Offsets<-1,0,0>>,
                  Arc<0,0,Offsets<0,1,0>>,Arc<0,0,Offsets<0,-1,0>>,
                  Arc<0,0,Offsets<0,0,1>>,Arc<0,0,Offsets<0,0,-1>>>;
using Solver2=RegionPushRelabel<Capacity,Capacity,Layout<Grid2,BlockDimensions<8,8>>,ThreadCount<1>,BlocksPerMemoryPage<4>>;
using Solver3=RegionPushRelabel<Capacity,Capacity,Layout<Grid3,BlockDimensions<8,8,8>>,ThreadCount<1>,BlocksPerMemoryPage<4>>;

// 构建指定维度的规则网格并验证割能量。
//
// Args:
//     source: 源端容量数组。
//     sink: 汇端容量数组。
//     fw: 各轴正向容量数组。
//     bw: 各轴反向容量数组。
//
// Returns:
//     标签数组及最大流的元组。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//     std::overflow_error: 网格规模或容量累计越界时。
//
// Notes:
//     构造阶段保留 GIL，计算阶段释放 GIL。
template<class Solver>
static py::tuple run(const Arr& source,const Arr& sink,const std::vector<Arr>& fw,const std::vector<Arr>& bw){
    const int dim=static_cast<int>(source.ndim());
    long dimensions[3]={1,1,1};
    size_t stride[3]={1,1,1}, n=1,padded=1;
    std::vector<py::ssize_t> shape;
    for(int i=0;i<dim;++i)shape.push_back(source.shape(i));
    for(int i=dim-1;i>=0;--i){
        if(shape[i]<1||shape[i]>INT_MAX-8)throw std::invalid_argument("Grid dimension out of range");
        dimensions[dim-1-i]=static_cast<long>(shape[i]);
        stride[i]=n;
        if(n>static_cast<size_t>(INT_MAX/4)/static_cast<size_t>(shape[i]))throw std::overflow_error("Grid too large");
        n*=shape[i];
        size_t p=(static_cast<size_t>(shape[i])+7)/8*8;
        if(padded>static_cast<size_t>(INT_MAX/4)/p)throw std::overflow_error("Padded grid too large");
        padded*=p;
    }
    if(sink.ndim()!=dim||fw.size()!=static_cast<size_t>(dim)||bw.size()!=fw.size())
        throw std::invalid_argument("Invalid grid shape or number of axis arrays");
    Capacity total=0;
    auto check=[&](const Arr& x){
        for(py::ssize_t i=0;i<x.size();++i){
            Capacity c=x.data()[i];
            if(c<0||c>((1LL<<60)-total))throw std::overflow_error("Grid capacities must be nonnegative, total <= 2^60");
            total+=c;
        }
    };
    for(int i=0;i<dim;++i)if(sink.shape(i)!=shape[i])throw std::invalid_argument("Terminal arrays must have equal shape");
    check(source);check(sink);
    for(int axis=0;axis<dim;++axis){
        if(fw[axis].ndim()!=dim||bw[axis].ndim()!=dim)throw std::invalid_argument("Invalid edge array rank");
        for(int i=0;i<dim;++i){
            auto expected=shape[i]-(i==axis?1:0);
            if(fw[axis].shape(i)!=expected||bw[axis].shape(i)!=expected)throw std::invalid_argument("Invalid edge array shape");
        }
        check(fw[axis]);check(bw[axis]);
    }
    // Construction is serialized by GIL, since upstream Layout initializes static state.
    Solver solver(dimensions);
    for(size_t i=0;i<n;++i)solver.add_terminal_weights(i,source.data()[i],sink.data()[i]);
    for(int a=0;a<dim;++a){
        size_t idx=0;
        for(size_t i=0;i<n;++i)if((i/stride[a])%static_cast<size_t>(shape[a])+1<static_cast<size_t>(shape[a])){
            solver.add_edge(i,i+stride[a],fw[a].data()[idx],bw[a].data()[idx]);++idx;
        }
    }
    py::array_t<unsigned char> labels(shape);
    Capacity flow;
    auto* output=labels.mutable_data();
    {
        py::gil_scoped_release release;
        solver.compute_maxflow();
        flow=solver.get_flow();
        for(size_t i=0;i<n;++i)output[i]=static_cast<unsigned char>(solver.get_segment(i));
    }
    // Verify returned cut before reporting a result.
    Capacity cut=0;
    auto l=labels.data();
    for(size_t i=0;i<n;++i)cut+=l[i]?source.data()[i]:sink.data()[i];
    for(int a=0;a<dim;++a){
        size_t idx=0;
        for(size_t i=0;i<n;++i)if((i/stride[a])%static_cast<size_t>(shape[a])+1<static_cast<size_t>(shape[a])){
            if(l[i]!=l[i+stride[a]])cut+=l[i]?bw[a].data()[idx]:fw[a].data()[idx];
            ++idx;
        }
    }
    if(cut!=flow)throw std::runtime_error("RegionPushRelabel cut/flow mismatch");
    return py::make_tuple(labels,flow);
}
// 按输入维度选择二维或三维网格求解器。
//
// Args:
//     source: 源端容量数组。
//     sink: 汇端容量数组。
//     fw: 各轴正向容量数组。
//     bw: 各轴反向容量数组。
//
// Returns:
//     标签数组及最大流；源为 0，汇为 1。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
static py::tuple solve(Arr source,Arr sink,std::vector<Arr> fw,std::vector<Arr> bw){
    if(source.ndim()==2)return run<Solver2>(source,sink,fw,bw);
    if(source.ndim()==3)return run<Solver3>(source,sink,fw,bw);
    throw std::invalid_argument("Grid must be 2D or 3D");
}
PYBIND11_MODULE(_region_push_relabel,m){
    m.doc()="实验性 RegionPushRelabel 规则网格最大流绑定。";
    m.def("solve",&solve, py::arg("source"), py::arg("sink"), py::arg("fw"), py::arg("bw"), R"doc(按输入维度选择二维或三维网格求解器。

Args:
    source: 源端容量数组。
    sink: 汇端容量数组。
    fw: 各轴正向容量数组。
    bw: 各轴反向容量数组。

Returns:
    标签数组及最大流；源为 0，汇为 1。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。)doc");
}
