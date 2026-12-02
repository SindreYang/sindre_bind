// 三角网格表面体素化：安全的坐标转换、SAT 相交测试与 NumPy 输出。
// 核心三角形-盒相交算法保留自上游 tribox2.h，来源及许可见同目录文件。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "upstream/tribox2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace {

using Point3 = std::array<double, 3>;
using GridShape = std::array<std::int64_t, 3>;

constexpr std::uint64_t kDefaultCandidateBudget = 10'000'000;
constexpr std::uint64_t kDefaultDenseBudget = 100'000'000;
constexpr std::int64_t kMaxExactFloatIndex = 1LL << 24;

// 将三维网格索引编码为连续 uint64 键，便于去重和排序。
// Args:
//   index: 网格中的三个非负索引。
//   shape: 网格三个轴的尺寸。
// Returns:
//   对应的线性体素索引。
std::uint64_t encode_index(const GridShape& index, const GridShape& shape) {
    return (static_cast<std::uint64_t>(index[0]) * static_cast<std::uint64_t>(shape[1])
            + static_cast<std::uint64_t>(index[1])) * static_cast<std::uint64_t>(shape[2])
            + static_cast<std::uint64_t>(index[2]);
}

// 验证形状乘积，防止线性索引和 NumPy 分配尺寸溢出。
// Args:
//   shape: 三维网格尺寸。
// Returns:
//   网格体素总数。
// Raises:
//   py::value_error: 尺寸非正、超过 float SAT 精确索引范围或乘积溢出。
std::uint64_t checked_grid_size(const GridShape& shape) {
    std::uint64_t total = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 || dimension > kMaxExactFloatIndex) {
            throw py::value_error("shape 的每个维度必须位于 [1, 2^24]，以保证 float SAT 索引精度");
        }
        const auto value = static_cast<std::uint64_t>(dimension);
        if (total > std::numeric_limits<std::uint64_t>::max() / value) {
            throw py::value_error("shape 乘积超出 uint64 索引范围");
        }
        total *= value;
    }
    if (total > static_cast<std::uint64_t>(std::numeric_limits<py::ssize_t>::max())) {
        throw py::value_error("shape 乘积超出 NumPy 数组尺寸范围");
    }
    return total;
}

// 计算三角形的候选体素包围盒，并转换为裁剪后的整数范围。
// Args:
//   triangle: 转换到体素坐标系的三角形。
//   shape: 网格尺寸。
//   lower: 输出的最小体素索引。
//   upper: 输出的最大体素索引。
// Returns:
//   三角形包围盒是否与体素网格相交。
bool candidate_bounds(
    const std::array<std::array<long double, 3>, 3>& triangle,
    const GridShape& shape,
    GridShape& lower,
    GridShape& upper
) {
    for (int axis = 0; axis < 3; ++axis) {
        long double minimum = triangle[0][axis];
        long double maximum = triangle[0][axis];
        for (int corner = 1; corner < 3; ++corner) {
            minimum = std::min(minimum, triangle[corner][axis]);
            maximum = std::max(maximum, triangle[corner][axis]);
        }
        // 体素 i 的闭包区间为 [i, i+1]；接触边界也属于相交。
        if (maximum < 0.0L || minimum > static_cast<long double>(shape[axis])) {
            return false;
        }
        const long double first = std::ceil(minimum - 1.0L - 1e-7L);
        const long double last = std::floor(maximum + 1e-7L);
        const long double clipped_first = std::max(0.0L, first);
        const long double clipped_last = std::min(
            static_cast<long double>(shape[axis] - 1), last
        );
        if (clipped_first > clipped_last) {
            return false;
        }
        lower[axis] = static_cast<std::int64_t>(clipped_first);
        upper[axis] = static_cast<std::int64_t>(clipped_last);
    }
    return true;
}

// 计算三角形表面体素占用；每次调用使用独立容器，可安全并发。
// Args:
//   vertices_object: (V,3) 实数顶点数组。
//   faces_object: (F,3) 整数三角面索引。
//   origin_object: 体素网格最小角点坐标。
//   voxel_size: 立方体体素边长。
//   shape: 三维网格尺寸。
//   return_dense: 是否同时返回稠密布尔占用网格。
//   max_candidate_tests: 所有三角形允许执行的最大 SAT 候选次数。
//   max_dense_voxels: 稠密输出允许分配的最大体素数。
// Returns:
//   稀疏 (K,3) int64 体素索引；return_dense=True 时返回 (indices, occupancy)。
py::object voxelize_surface(
    py::array vertices_object,
    py::array faces_object,
    py::array origin_object,
    double voxel_size,
    GridShape shape,
    bool return_dense,
    std::uint64_t max_candidate_tests,
    std::uint64_t max_dense_voxels
) {
    if (vertices_object.ndim() != 2 || vertices_object.shape(1) != 3) {
        throw py::value_error("vertices 必须是 (V,3) 数组");
    }
    if (faces_object.ndim() != 2 || faces_object.shape(1) != 3) {
        throw py::value_error("faces 必须是 (F,3) 数组");
    }
    const char vertex_kind = vertices_object.dtype().kind();
    if (vertex_kind != 'i' && vertex_kind != 'u' && vertex_kind != 'f') {
        throw py::type_error("vertices 必须是实数数组");
    }
    const char face_kind = faces_object.dtype().kind();
    if (face_kind != 'i' && face_kind != 'u') {
        throw py::type_error("faces 必须是整数索引数组");
    }
    if (!std::isfinite(voxel_size) || voxel_size <= 0.0) {
        throw py::value_error("voxel_size 必须是有限正数");
    }
    if (max_candidate_tests == 0 || max_dense_voxels == 0) {
        throw py::value_error("资源预算必须大于零");
    }
    const std::uint64_t total_cells = checked_grid_size(shape);
    if (return_dense && total_cells > max_dense_voxels) {
        throw py::value_error("稠密占用网格超过 max_dense_voxels 资源预算");
    }

    auto vertices_array = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(vertices_object);
    auto faces_array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(faces_object);
    auto origin_array = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(origin_object);
    if (!vertices_array || !faces_array || !origin_array) {
        throw py::type_error("vertices、faces 或 origin 无法转换为连续数值数组");
    }
    if (origin_array.ndim() != 1 || origin_array.shape(0) != 3) {
        throw py::value_error("origin 必须是 (3,) 数组");
    }
    const char origin_kind = origin_object.dtype().kind();
    if (origin_kind != 'i' && origin_kind != 'u' && origin_kind != 'f') {
        throw py::type_error("origin 必须是实数数组");
    }

    Point3 origin{};
    for (int axis = 0; axis < 3; ++axis) {
        origin[axis] = origin_array.data()[axis];
        if (!std::isfinite(origin[axis])) {
            throw py::value_error("origin 不能包含 NaN 或 Inf");
        }
        const double upper = origin[axis] + voxel_size * static_cast<double>(shape[axis]);
        if (!std::isfinite(upper) || upper <= origin[axis]) {
            throw py::value_error("网格物理范围溢出或低于坐标可分辨精度");
        }
    }

    const py::ssize_t vertex_count = vertices_array.shape(0);
    const py::ssize_t face_count = faces_array.shape(0);
    std::vector<Point3> vertices(static_cast<std::size_t>(vertex_count));
    std::vector<std::array<std::int64_t, 3>> faces(static_cast<std::size_t>(face_count));

    // 在持有 GIL 时复制输入，防止释放 GIL 后其他线程修改 NumPy 源数组。
    const double* vertex_data = vertices_array.data();
    for (py::ssize_t i = 0; i < vertex_count; ++i) {
        for (int axis = 0; axis < 3; ++axis) {
            const double value = vertex_data[i * 3 + axis];
            if (!std::isfinite(value)) {
                throw py::value_error("vertices 不能包含 NaN 或 Inf");
            }
            vertices[static_cast<std::size_t>(i)][axis] = value;
        }
    }
    const std::int64_t* face_data = faces_array.data();
    for (py::ssize_t i = 0; i < face_count; ++i) {
        for (int corner = 0; corner < 3; ++corner) {
            const std::int64_t index = face_data[i * 3 + corner];
            if (index < 0 || index >= vertex_count) {
                throw py::value_error("faces 包含越界顶点索引");
            }
            faces[static_cast<std::size_t>(i)][corner] = index;
        }
    }

    std::vector<std::uint64_t> occupied;
    std::uint64_t tested_candidates = 0;
    float half_size[3] = {0.5f, 0.5f, 0.5f};

    {
        py::gil_scoped_release release;
        for (const auto& face : faces) {
            std::array<std::array<long double, 3>, 3> local{};
            for (int corner = 0; corner < 3; ++corner) {
                const auto& point = vertices[static_cast<std::size_t>(face[corner])];
                for (int axis = 0; axis < 3; ++axis) {
                    const long double value =
                        (static_cast<long double>(point[axis]) - static_cast<long double>(origin[axis]))
                        / static_cast<long double>(voxel_size);
                    if (!std::isfinite(value)) {
                        throw std::overflow_error("顶点转换到体素坐标系时溢出");
                    }
                    local[corner][axis] = value;
                }
            }

            GridShape lower{};
            GridShape upper{};
            if (!candidate_bounds(local, shape, lower, upper)) {
                continue;
            }

            std::array<std::array<float, 3>, 3> triangle{};
            for (int corner = 0; corner < 3; ++corner) {
                for (int axis = 0; axis < 3; ++axis) {
                    const long double value = local[corner][axis];
                    if (value > static_cast<long double>(kMaxExactFloatIndex)
                        || value < -static_cast<long double>(kMaxExactFloatIndex)) {
                        throw std::overflow_error(
                            "与网格相交的三角形超出上游 float SAT 的精确坐标范围"
                        );
                    }
                    triangle[corner][axis] = static_cast<float>(value);
                }
            }

            // 精确退化三角形不占用体素，避免零法线平面测试产生伪相交。
            const long double e0x = local[1][0] - local[0][0];
            const long double e0y = local[1][1] - local[0][1];
            const long double e0z = local[1][2] - local[0][2];
            const long double e1x = local[2][0] - local[0][0];
            const long double e1y = local[2][1] - local[0][1];
            const long double e1z = local[2][2] - local[0][2];
            const long double cx = e0y * e1z - e0z * e1y;
            const long double cy = e0z * e1x - e0x * e1z;
            const long double cz = e0x * e1y - e0y * e1x;
            if (cx == 0.0L && cy == 0.0L && cz == 0.0L) {
                continue;
            }

            std::uint64_t candidate_count = 1;
            for (int axis = 0; axis < 3; ++axis) {
                const auto extent = static_cast<std::uint64_t>(upper[axis] - lower[axis] + 1);
                if (candidate_count > std::numeric_limits<std::uint64_t>::max() / extent) {
                    throw std::overflow_error("三角形候选体素数量溢出");
                }
                candidate_count *= extent;
            }
            if (candidate_count > max_candidate_tests - tested_candidates) {
                throw std::runtime_error("SAT 候选次数超过 max_candidate_tests 资源预算");
            }
            tested_candidates += candidate_count;

            for (std::int64_t x = lower[0]; x <= upper[0]; ++x) {
                for (std::int64_t y = lower[1]; y <= upper[1]; ++y) {
                    for (std::int64_t z = lower[2]; z <= upper[2]; ++z) {
                        float center[3] = {
                            static_cast<float>(x) + 0.5f,
                            static_cast<float>(y) + 0.5f,
                            static_cast<float>(z) + 0.5f,
                        };
                        if (triBoxOverlap(
                            center, half_size,
                            triangle[0].data(),
                            triangle[1].data(),
                            triangle[2].data()
                        )) {
                            occupied.push_back(encode_index({x, y, z}, shape));
                        }
                    }
                }
            }
        }
    }

    std::sort(occupied.begin(), occupied.end());
    occupied.erase(std::unique(occupied.begin(), occupied.end()), occupied.end());
    const auto& keys = occupied;
    py::array_t<std::int64_t> indices({
        static_cast<py::ssize_t>(keys.size()), py::ssize_t(3)
    });
    std::int64_t* output = indices.mutable_data();
    for (std::size_t i = 0; i < keys.size(); ++i) {
        std::uint64_t key = keys[i];
        const auto z = key % static_cast<std::uint64_t>(shape[2]);
        key /= static_cast<std::uint64_t>(shape[2]);
        const auto y = key % static_cast<std::uint64_t>(shape[1]);
        const auto x = key / static_cast<std::uint64_t>(shape[1]);
        output[i * 3] = static_cast<std::int64_t>(x);
        output[i * 3 + 1] = static_cast<std::int64_t>(y);
        output[i * 3 + 2] = static_cast<std::int64_t>(z);
    }

    if (!return_dense) {
        return indices;
    }
    py::array_t<bool> dense({
        static_cast<py::ssize_t>(shape[0]),
        static_cast<py::ssize_t>(shape[1]),
        static_cast<py::ssize_t>(shape[2]),
    });
    bool* dense_data = dense.mutable_data();
    std::fill(dense_data, dense_data + static_cast<std::size_t>(total_cells), false);
    for (const auto key : keys) {
        dense_data[static_cast<std::size_t>(key)] = true;
    }
    return py::make_tuple(indices, dense);
}

}  // namespace

PYBIND11_MODULE(_libvoxelize, module) {
    module.doc() = "CPU 三角网格表面体素化模块。";

    module.def(
        "voxelize_surface",
        &voxelize_surface,
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("origin"),
        py::arg("voxel_size"),
        py::arg("shape"),
        py::arg("return_dense") = false,
        py::arg("max_candidate_tests") = kDefaultCandidateBudget,
        py::arg("max_dense_voxels") = kDefaultDenseBudget,
        "使用上游 Triangle-Box SAT 算法标记表面相交体素；不填充网格内部。"
    );
}
