// TRW-S 原生成对能量优化绑定，支持 Potts 与一般代价。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>
#include "MRFEnergy.h"

namespace py = pybind11;
using RealArray = py::array_t<double, py::array::c_style>;
using EdgeArray = py::array_t<long long, py::array::c_style>;
using Solver = MRFEnergy<TypeGeneral>;

// 使用顺序树重加权消息求解成对能量。
//
// Args:
//     unary: 连续 (N, K) 双精度一元代价。
//     edges: 连续 (M, 2) 整数边，端点递增。
//     weights: 连续 (M,) 边权。
//     smooth: 连续 (K, K) 成对代价。
//     max_iterations: 正整数迭代上限。
//     tolerance: 非负容差。
//
// Returns:
//     标签、能量、下界、迭代次数的元组。
//
// Raises:
//     std::invalid_argument: 输入形状、索引或选项无效时。
//     std::runtime_error: 原生求解失败时。
//
// Notes:
//     求解阶段释放 GIL。
static py::tuple solve(RealArray unary, EdgeArray edges, RealArray weights,
                       RealArray smooth, int max_iterations, double tolerance) {
    auto u = unary.unchecked<2>();
    auto e = edges.unchecked<2>();
    auto w = weights.unchecked<1>();
    auto s = smooth.unchecked<2>();
    const auto n = u.shape(0), k = u.shape(1), m = e.shape(0);
    if (n < 1 || n > std::numeric_limits<int>::max()/4 || k < 2 || k > 4096 ||
        m > std::numeric_limits<int>::max()/4 || e.shape(1) != 2 ||
        w.shape(0) != m || s.shape(0) != k || s.shape(1) != k)
        throw std::invalid_argument("Invalid TRW-S input shape or size");
    if (max_iterations < 1 || !std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("Invalid TRW-S stopping criteria");
    const auto check = [](double x) {
        if (!std::isfinite(x) || std::abs(x) > 1e100)
            throw std::invalid_argument("TRW-S costs must be finite and within 1e100");
    };
    bool potts = s(0,1) >= 0;
    for (py::ssize_t i=0; i<k; ++i)
        for (py::ssize_t j=0; j<k; ++j) {
            check(s(i,j));
            potts = potts && s(i,j) == (i==j ? 0.0 : s(0,1));
        }
    double max_smooth = 0;
    for (py::ssize_t i=0; i<k; ++i)
        for (py::ssize_t j=0; j<k; ++j)
            max_smooth = std::max(max_smooth, std::abs(s(i,j)));
    for (py::ssize_t i=0; i<m; ++i) {
        if (e(i,0)<0 || e(i,0)>=e(i,1) || e(i,1)>=n)
            throw std::invalid_argument("Edges require 0 <= first < second < number of sites");
        check(w(i)); check(w(i)*max_smooth);
    }
    for (py::ssize_t i=0; i<n; ++i)
        for (py::ssize_t j=0; j<k; ++j) check(u(i,j));

    Solver solver{TypeGeneral::GlobalSize()};
    std::vector<Solver::NodeId> nodes(static_cast<size_t>(n));
    std::vector<double> row(static_cast<size_t>(k));
    for (py::ssize_t i=0; i<n; ++i) {
        for (py::ssize_t j=0; j<k; ++j) row[j]=u(i,j);
        nodes[i]=solver.AddNode(TypeGeneral::LocalSize(static_cast<int>(k)), TypeGeneral::NodeData(row.data()));
    }
    std::vector<double> table;
    for (py::ssize_t i=0; i<m; ++i) {
        if (potts && w(i)>=0) {
            solver.AddEdge(nodes[e(i,0)],nodes[e(i,1)],TypeGeneral::EdgeData(TypeGeneral::POTTS,w(i)*s(0,1)));
        } else {
            table.resize(static_cast<size_t>(k)*k);
            for (py::ssize_t a=0; a<k; ++a)
                for (py::ssize_t b=0; b<k; ++b) table[a+k*b]=w(i)*s(a,b);
            solver.AddEdge(nodes[e(i,0)],nodes[e(i,1)],TypeGeneral::EdgeData(TypeGeneral::GENERAL,table.data()));
        }
    }
    Solver::Options options;
    options.m_iterMax=max_iterations;
    options.m_eps=tolerance;
    options.m_printMinIter=std::numeric_limits<int>::max();
    options.m_printIter=std::numeric_limits<int>::max();
    double lower=0, energy=0;
    int iterations;
    py::array_t<int> labels(n);
    auto out=labels.mutable_unchecked<1>();
    {
        py::gil_scoped_release release;
        iterations=solver.Minimize_TRW_S(options,lower,energy);
        for (py::ssize_t i=0; i<n; ++i) out(i)=solver.GetSolution(nodes[i]);
    }
    if (!std::isfinite(lower) || !std::isfinite(energy))
        throw std::runtime_error("TRW-S returned a non-finite objective");
    return py::make_tuple(labels,energy,lower,iterations);
}
PYBIND11_MODULE(_trws,m) {
    m.doc()="TRW-S 原生成对能量优化绑定，支持 Potts 与一般代价。";
    m.def("solve",&solve,py::arg("unary").noconvert(),py::arg("edges").noconvert(),
          py::arg("weights").noconvert(),py::arg("smooth").noconvert(),
          py::arg("max_iterations"),py::arg("tolerance"), R"doc(使用顺序树重加权消息求解成对能量。

Args:
    unary: 连续 (N, K) 双精度一元代价。
    edges: 连续 (M, 2) 整数边，端点递增。
    weights: 连续 (M,) 边权。
    smooth: 连续 (K, K) 成对代价。
    max_iterations: 正整数迭代上限。
    tolerance: 非负容差。

Returns:
    标签、能量、下界、迭代次数的元组。

Raises:
    ValueError: 输入形状、索引或选项无效时。
    RuntimeError: 原生求解失败时。

Notes:
    求解阶段释放 GIL。)doc");
}
