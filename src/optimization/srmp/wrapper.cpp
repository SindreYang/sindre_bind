#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include "SRMP.h"

namespace py=pybind11;
using Arr=py::array_t<double,py::array::c_style>;
using Scope=py::array_t<int,py::array::c_style>;
static py::tuple solve(const Arr& unary,const std::vector<Scope>& scopes,const std::vector<Arr>& costs,int iterations,double tolerance){
    if(unary.ndim()!=2||unary.shape(0)<1||unary.shape(0)>10000000||unary.shape(1)<2||unary.shape(1)>4096||scopes.size()!=costs.size()||iterations<1||!std::isfinite(tolerance)||tolerance<0)
        throw std::invalid_argument("Invalid SRMP input or iteration controls");
    int n=static_cast<int>(unary.shape(0)), k=static_cast<int>(unary.shape(1));
    if(unary.size()>20000000)throw std::overflow_error("SRMP unary budget exceeded");
    size_t total=static_cast<size_t>(unary.size());
    auto check=[](const Arr& a){for(py::ssize_t j=0;j<a.size();++j)if(!std::isfinite(a.data()[j])||std::abs(a.data()[j])>1e100)throw std::invalid_argument("SRMP costs must be finite and bounded");};
    check(unary);
    std::vector<double> values(unary.data(),unary.data()+unary.size());
    std::vector<std::vector<int>> indices;
    std::vector<std::vector<double>> tables;
    for(size_t i=0;i<scopes.size();++i){
        const auto& s=scopes[i];const auto& c=costs[i];
        if(s.ndim()!=1||s.size()<2||s.size()>20)throw std::invalid_argument("Factor arity must be 2..20");
        size_t size=1;std::vector<int> idx;
        for(py::ssize_t j=0;j<s.size();++j){
            int v=s.data()[j];
            if(v<0||v>=n||std::find(idx.begin(),idx.end(),v)!=idx.end())throw std::invalid_argument("Invalid or duplicate factor index");
            idx.push_back(v);
            if(size>10000000/static_cast<size_t>(k))throw std::overflow_error("SRMP factor table too large");
            size*=k;
        }
        if(c.ndim()!=1||static_cast<size_t>(c.size())!=size)throw std::invalid_argument("Incorrect factor table length");
        if(size>20000000-total)throw std::overflow_error("SRMP cost table budget exceeded");
        total+=size;check(c);indices.push_back(std::move(idx));tables.emplace_back(c.data(),c.data()+size);
    }
    py::array_t<int> labels(n);auto* result=labels.mutable_data();double bound=0;
    if(indices.empty()){
        for(int i=0;i<n;++i){auto row=values.data()+static_cast<size_t>(i)*k;result[i]=static_cast<int>(std::min_element(row,row+k)-row);bound+=row[result[i]];}
    }else{
        py::gil_scoped_release release;
        Energy energy(n);
        for(int i=0;i<n;++i)energy.AddNode(k,values.data()+static_cast<size_t>(i)*k);
        for(size_t i=0;i<indices.size();++i)energy.AddFactor(static_cast<int>(indices[i].size()),indices[i].data(),tables[i].data());
        Energy::Options opts;opts.method=Energy::Options::SRMP;opts.iter_max=iterations;opts.eps=tolerance;opts.verbose=false;opts.print_times=false;opts.compute_solution_period=1;
        bound=energy.Solve(opts);
        for(int i=0;i<n;++i){result[i]=energy.GetSolution(i);if(result[i]<0||result[i]>=k)throw std::runtime_error("Invalid SRMP solution");}
    }
    if(!std::isfinite(bound))throw std::runtime_error("Nonfinite SRMP lower bound");
    return py::make_tuple(labels,bound);
}
PYBIND11_MODULE(_srmp,m){m.def("solve",&solve);}
