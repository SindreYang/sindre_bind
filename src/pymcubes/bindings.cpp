// PyMCubes 原生绑定：有限标量场校验、等值面提取、NumPy 输出。
// 上游算法与许可见 upstream/，维护封装使用 C++20。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "upstream/marchingcubes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

// 从连续标量场快照提取等值面；计算阶段释放 GIL。
// Args: input 为三维数组，level 为等值面阈值。
// Returns: 独立顶点与三角面数组。
template<class T>
py::tuple extract(py::array_t<T, py::array::c_style | py::array::forcecast> input, double level) {
    const auto nx = input.shape(0), ny = input.shape(1), nz = input.shape(2);
    // The upstream routine reuses edges across cells, so it must see an immutable field.
    // A single validated snapshot permits concurrent independent calls without the GIL.
    std::vector<T> field;
    field.reserve(static_cast<size_t>(input.size()));
    const T* p = input.data();
    if (reinterpret_cast<std::uintptr_t>(p) % alignof(T))
        throw py::value_error("unaligned native volume; use the public wrapper");
    for (py::ssize_t i = 0; i < input.size(); ++i) {
        const T v = p[i];
        if (!std::isfinite(v)) throw py::value_error("volume must contain finite values");
        field.push_back(v);
    }
    std::vector<double> vertices;
    std::vector<size_t> faces;
    {
        py::gil_scoped_release release;
        const std::array<double, 3> lo{0, 0, 0};
        const std::array<double, 3> hi{double(nx-1), double(ny-1), double(nz-1)};
        const auto sample = [&](double x, double y, double z) {
            return static_cast<double>(field[(static_cast<size_t>(x)*static_cast<size_t>(ny)
                + static_cast<size_t>(y))*static_cast<size_t>(nz) + static_cast<size_t>(z)]);
        };
        mc::marching_cubes(lo, hi, static_cast<int>(nx), static_cast<int>(ny),
            static_cast<int>(nz), sample, level, vertices, faces);
        if (vertices.size() > static_cast<size_t>(std::numeric_limits<py::ssize_t>::max()) ||
            faces.size() > static_cast<size_t>(std::numeric_limits<py::ssize_t>::max()))
            throw std::overflow_error("mesh exceeds NumPy size limits");
        for (size_t index : faces)
            if (index >= vertices.size()/3) throw std::runtime_error("invalid upstream face index");
    }
    py::array_t<double> v({static_cast<py::ssize_t>(vertices.size()/3), py::ssize_t(3)});
    py::array_t<int64_t> f({static_cast<py::ssize_t>(faces.size()/3), py::ssize_t(3)});
    auto* vp = v.mutable_data();
    auto* fp = f.mutable_data();
    {
        py::gil_scoped_release release;
        std::copy(vertices.begin(), vertices.end(), vp);
        std::copy(faces.begin(), faces.end(), fp);
    }
    return py::make_tuple(v, f);
}

// 校验数组形状、类型及阈值，并分派 float32 / float64 路径。
// Args: volume 为三维数值数组；level 为有限阈值。
// Returns: 顶点及三角面。
py::tuple marching_cubes(py::array volume, double level) {
    if (volume.ndim() != 3) throw py::value_error("volume must be a 3D array");
    if (!std::isfinite(level)) throw py::value_error("level must be finite");
    for (int i = 0; i < 3; ++i)
        if (volume.shape(i) < 2 || volume.shape(i) > std::numeric_limits<int>::max())
            throw py::value_error("each volume dimension must be in [2, INT_MAX]");
    const char kind = volume.dtype().kind();
    if (kind != 'b' && kind != 'i' && kind != 'u' && kind != 'f')
        throw py::type_error("volume must be real numeric or boolean");
    if (volume.dtype().is(py::dtype::of<float>()))
        return extract<float>(volume.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(), level);
    return extract<double>(volume.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(), level);
}
PYBIND11_MODULE(_pymcubes, m) {
    m.doc() = "CPU 三维等值面提取原生模块。";
    m.def("marching_cubes", &marching_cubes, py::arg("volume"), py::arg("level") = 0.0,
          "提取三维标量场等值面，返回 float64 顶点及 int64 面索引。");
}
