// GCO 多标签图割原生绑定，负责通用图优化、代价管理和规则网格边生成。

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <exception>
#include <cmath>
#include <vector>
#include <set>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <cstddef>
#include <iostream>   // 调试输出

// 定义调试宏，设为1启用调试输出，0关闭
#define GCO_DEBUG 0

// 必须在包含 GCoptimization.h 之前定义宏
#define GCO_MAX_ENERGYTERM 1000000000

#include "GCoptimization.h"

namespace py = pybind11;

// 缩放因子全部设为1（无缩放）
constexpr int UNARY_SCALE = 1;
constexpr int PAIRWISE_SCALE = 1;
constexpr int SMOOTH_SCALE = 1;
constexpr int MAX_ENERGY_TERM = 1000000000;  // 与库内部一致

// -----------------------------------------------------------------------------
// 将浮点代价转换为整数，并检查溢出。
// -----------------------------------------------------------------------------
// 转换代价数组为原生整数代价。
//
// Args:
//     arr: 一维或二维连续代价数组。
//     scale: 浮点代价缩放系数。
//     name: 调试用参数名称。
//
// Returns:
//     整数代价向量。
//
// Raises:
//     std::invalid_argument: 输入形状、类型或参数无效时。
//     std::overflow_error: 超出原生代价安全范围时。
template<typename T>
std::vector<int> ScaleAndRound(py::array_t<T, py::array::c_style | py::array::forcecast> arr, int scale, const char* name) {
    py::buffer_info buf = arr.request();
    if (buf.ndim != 1 && buf.ndim != 2) {
        throw std::invalid_argument("Array must be 1D or 2D");
    }
    size_t size = buf.size;
    T* data = static_cast<T*>(buf.ptr);
    std::vector<int> result(size);

#if GCO_DEBUG
    std::cout << "[DEBUG] " << name << " array: size=" << size << ", scale=" << scale << std::endl;
    if (size > 0) {
        std::cout << "[DEBUG] first few input values: ";
        for (size_t i = 0; i < std::min(size, (size_t)5); ++i) {
            std::cout << data[i] << " ";
        }
        std::cout << std::endl;
    }
#endif

    if constexpr (std::is_floating_point_v<T>) {
        for (size_t i = 0; i < size; ++i) {
            double val = static_cast<double>(data[i]) * scale;
            if (!std::isfinite(val) || val > MAX_ENERGY_TERM || val < -MAX_ENERGY_TERM) {
                throw std::overflow_error("Energy term too large after scaling");
            }
            result[i] = static_cast<int>(std::round(val));
        }
    } else {
        // 整数代价检查范围后直接赋值。
        for (size_t i = 0; i < size; ++i) {
            if (static_cast<long long>(data[i]) > MAX_ENERGY_TERM ||
                static_cast<long long>(data[i]) < -MAX_ENERGY_TERM) {
                throw std::overflow_error("Energy term too large");
            }
            result[i] = static_cast<int>(data[i]);
        }
    }

#if GCO_DEBUG
    if (size > 0) {
        std::cout << "[DEBUG] first few scaled values: ";
        for (size_t i = 0; i < std::min(size, (size_t)5); ++i) {
            std::cout << result[i] << " ";
        }
        std::cout << std::endl;
    }
#endif

    return result;
}

// -----------------------------------------------------------------------------
// 原生图对象的 RAII 包装。
// -----------------------------------------------------------------------------
// 检查并量化单个代价。
//
// Args:
//     cost: 原始代价值。
//     scale: 缩放系数。
//
// Returns:
//     量化后的整数代价。
//
// Raises:
//     std::overflow_error: 超出原生代价安全范围时。
static long long checked_cost(double cost, int scale) {
    double value = cost * scale;
    if (!std::isfinite(value) || std::abs(value) > MAX_ENERGY_TERM) {
        throw std::overflow_error("Cost must be finite and within the supported range");
    }
    return static_cast<long long>(std::round(value));
}

// 管理原生 GCoptimizationGeneralGraph 及其代价缓冲区。
//
// Notes:
//     禁止复制，保留 Python 回调和原生代价存储的生命周期。
class GCOWrapper {
public:
    using SiteID = GCoptimization::SiteID;
    using LabelID = GCoptimization::LabelID;
    using EnergyType = GCoptimization::EnergyType;

    // 构造指定规模的原生图。
    //
    // Args:
    //     num_sites: 正整数节点数。
    //     num_labels: 至少两个标签。
    //
    // Raises:
    //     std::invalid_argument: 输入形状、类型或参数无效时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 创建原生图失败时。
    GCOWrapper(SiteID num_sites, LabelID num_labels)
        : num_sites_(num_sites), num_labels_(num_labels) {
        if (num_sites < 1 || num_labels < 2) {
            throw std::invalid_argument("Graph requires at least one site and two labels");
        }
        if (static_cast<long long>(num_sites)*num_labels > std::numeric_limits<int>::max() ||
            static_cast<long long>(num_labels)*num_labels > std::numeric_limits<int>::max()) {
            throw std::overflow_error("GCO cost table exceeds supported index range");
        }
        try {
            gco_ = new GCoptimizationGeneralGraph(num_sites, num_labels);
#if GCO_DEBUG
            std::cout << "[DEBUG] GCOWrapper created: sites=" << num_sites
                      << ", labels=" << num_labels << std::endl;
#endif
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Failed to create GCO: ") + e.what());
        }
    }

    // 释放原生图及其资源。
    ~GCOWrapper() {
        delete gco_;
#if GCO_DEBUG
        std::cout << "[DEBUG] GCOWrapper destroyed" << std::endl;
#endif
    }

    // 禁止复制。
    // 禁止复制原生图对象。
    GCOWrapper(const GCOWrapper&) = delete;
    // 禁止复制赋值，避免共享原生所有权。
    GCOWrapper& operator=(const GCOWrapper&) = delete;

    // 设置所有节点的一元代价。
    //
    // Args:
    //     unary: (节点数, 标签数) 代价数组。
    //
    // Raises:
    //     std::invalid_argument: 输入形状、类型或参数无效时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 图处于求解状态时。
    //
    // Notes:
    //     代价缓冲区由包装对象持有。
    void set_data_cost(py::array unary) {
        check_idle();
        py::buffer_info buf = unary.request();
        if (buf.ndim != 2 ||
            buf.shape[0] != num_sites_ ||
            buf.shape[1] != num_labels_) {
            throw std::invalid_argument(
                "Unary cost shape must be (" + std::to_string(num_sites_) +
                ", " + std::to_string(num_labels_) + ")");
        }

        if (unary.dtype().is(py::dtype::of<double>())) {
            data_cost_storage_ = ScaleAndRound<double>(unary, UNARY_SCALE, "unary(double)");
        } else if (unary.dtype().is(py::dtype::of<float>())) {
            data_cost_storage_ = ScaleAndRound<float>(unary, UNARY_SCALE, "unary(float)");
        } else if (unary.dtype().is(py::dtype::of<int>()) ||
                   unary.dtype().is(py::dtype::of<long>()) ||
                   unary.dtype().is(py::dtype::of<long long>())) {
            data_cost_storage_ = ScaleAndRound<long long>(unary, 1, "unary(int)");
        } else {
            throw std::invalid_argument("Unsupported dtype for unary cost");
        }
        gco_->setDataCost(data_cost_storage_.data());
#if GCO_DEBUG
        std::cout << "[DEBUG] setDataCost called, pointer=" << data_cost_storage_.data() << std::endl;
#endif
    }

    // 设置单个节点与标签的一元代价。
    //
    // Args:
    //     site: 节点索引。
    //     label: 标签索引。
    //     cost: 代价值。
    //
    // Raises:
    //     std::out_of_range: 索引越界时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 图处于求解状态时。
    void set_site_data_cost(SiteID site, LabelID label, double cost) {
        check_idle();
        if (site < 0 || site >= num_sites_ || label < 0 || label >= num_labels_) {
            throw std::out_of_range("Site or label index out of bounds");
        }
        long long scaled = checked_cost(cost, UNARY_SCALE);
        if (scaled > MAX_ENERGY_TERM || scaled < -MAX_ENERGY_TERM) {
            throw std::overflow_error("Energy term too large after scaling");
        }
        if (!data_cost_storage_.empty()) {
            data_cost_storage_[static_cast<size_t>(site) * num_labels_ + label] = static_cast<int>(scaled);
            gco_->setDataCost(data_cost_storage_.data());
        } else {
            gco_->setDataCost(site, label, static_cast<int>(scaled));
        }
#if GCO_DEBUG
        std::cout << "[DEBUG] setSiteDataCost: site=" << site << ", label=" << label
                  << ", cost=" << cost << " -> scaled=" << scaled << std::endl;
#endif
    }

    // 添加一条带权边。
    //
    // Args:
    //     s1: 较小节点索引。
    //     s2: 较大节点索引。
    //     weight: 非负边权。
    //
    // Raises:
    //     std::invalid_argument: 输入形状、类型或参数无效时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 图处于求解状态时。
    void set_neighbor_pair(SiteID s1, SiteID s2, double weight) {
        check_idle();
        if (s1 < 0 || s1 >= num_sites_ || s2 < 0 || s2 >= num_sites_ || s1 >= s2) {
            throw std::invalid_argument(
                "Invalid neighbor pair: s1=" + std::to_string(s1) +
                ", s2=" + std::to_string(s2) + " (s1 < s2 required)");
        }
        long long scaled = checked_cost(weight, PAIRWISE_SCALE);
        if (scaled > MAX_ENERGY_TERM || scaled < -MAX_ENERGY_TERM) {
            throw std::overflow_error("Edge weight too large after scaling");
        }
        check_weight(scaled);
        if (edges_.count({s1,s2})) throw std::invalid_argument("Duplicate graph edge");
        gco_->setNeighbors(s1, s2, static_cast<int>(scaled));
        edges_.insert({s1,s2});
        max_weight_ = std::max(max_weight_, scaled);
#if GCO_DEBUG
        std::cout << "[DEBUG] setNeighborPair: (" << s1 << "," << s2 << ") weight="
                  << weight << " -> scaled=" << scaled << std::endl;
#endif
    }

    // 验证并批量添加图边。
    //
    // Args:
    //     sites1: 较小端点索引数组。
    //     sites2: 较大端点索引数组。
    //     weights: 等长非负边权数组。
    //
    // Raises:
    //     std::invalid_argument: 输入形状、类型或参数无效时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 图处于求解状态时。
    void set_all_neighbors(py::array_t<long long, py::array::c_style | py::array::forcecast> sites1,
                           py::array_t<long long, py::array::c_style | py::array::forcecast> sites2,
                           py::array weights) {
        check_idle();
        py::buffer_info buf1 = sites1.request();
        py::buffer_info buf2 = sites2.request();
        if (buf1.ndim != 1 || buf2.ndim != 1 || buf1.size != buf2.size) {
            throw std::invalid_argument("sites1 and sites2 must be 1D arrays of equal length");
        }
        size_t n = buf1.size;
        long long* s1 = static_cast<long long*>(buf1.ptr);
        long long* s2 = static_cast<long long*>(buf2.ptr);

        auto weight_buf = weights.request();
        if (weight_buf.ndim != 1 || static_cast<size_t>(weight_buf.size) != n) {
            throw std::invalid_argument("weights must be a 1D array with one value per edge");
        }
        for (size_t i = 0; i < n; ++i) {
            if (s1[i] < 0 || s2[i] < 0 || s1[i] >= s2[i] || s2[i] >= num_sites_) {
                throw std::invalid_argument("Each edge must satisfy 0 <= site1 < site2 < num_sites");
            }
        }
        std::vector<int> scaled_weights;
        if (weights.dtype().is(py::dtype::of<double>())) {
            scaled_weights = ScaleAndRound<double>(weights, PAIRWISE_SCALE, "edge_weights(double)");
        } else if (weights.dtype().is(py::dtype::of<float>())) {
            scaled_weights = ScaleAndRound<float>(weights, PAIRWISE_SCALE, "edge_weights(float)");
        } else if (weights.dtype().is(py::dtype::of<int>()) ||
                   weights.dtype().is(py::dtype::of<long>()) ||
                   weights.dtype().is(py::dtype::of<long long>())) {
            scaled_weights = ScaleAndRound<long long>(weights, 1, "edge_weights(int)");
        } else {
            throw std::invalid_argument("Unsupported dtype for edge weights");
        }

        std::set<std::pair<SiteID,SiteID>> pending;
        for (size_t i = 0; i < n; ++i) {
            check_weight(scaled_weights[i]);
            auto pair = std::make_pair(static_cast<SiteID>(s1[i]),static_cast<SiteID>(s2[i]));
            if (edges_.count(pair) || !pending.insert(pair).second)
                throw std::invalid_argument("Duplicate graph edge");
        }
        for (size_t i = 0; i < n; ++i) {
            gco_->setNeighbors(s1[i], s2[i], scaled_weights[i]);
            edges_.insert({s1[i],s2[i]});
            max_weight_ = std::max(max_weight_, static_cast<long long>(scaled_weights[i]));
        }
#if GCO_DEBUG
        std::cout << "[DEBUG] setAllNeighbors: added " << n << " edges" << std::endl;
#endif
    }

    // 设置标签间共享平滑代价。
    //
    // Args:
    //     smooth: (标签数, 标签数) 非负代价数组。
    //
    // Raises:
    //     std::invalid_argument: 输入形状、类型或参数无效时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 图处于求解状态时。
    void set_smooth_cost(py::array smooth) {
        check_idle();
        py::buffer_info buf = smooth.request();
        if (buf.ndim != 2 ||
            buf.shape[0] != num_labels_ ||
            buf.shape[1] != num_labels_) {
            throw std::invalid_argument(
                "Smooth cost shape must be (" + std::to_string(num_labels_) +
                ", " + std::to_string(num_labels_) + ")");
        }

        std::vector<int> candidate;
        if (smooth.dtype().is(py::dtype::of<double>())) {
            candidate = ScaleAndRound<double>(smooth, SMOOTH_SCALE, "smooth(double)");
        } else if (smooth.dtype().is(py::dtype::of<float>())) {
            candidate = ScaleAndRound<float>(smooth, SMOOTH_SCALE, "smooth(float)");
        } else if (smooth.dtype().is(py::dtype::of<int>()) ||
                   smooth.dtype().is(py::dtype::of<long>()) ||
                   smooth.dtype().is(py::dtype::of<long long>())) {
            candidate = ScaleAndRound<long long>(smooth, 1, "smooth(int)");
        } else {
            throw std::invalid_argument("Unsupported dtype for smooth cost");
        }
        long long maximum = 0;
        for (int value : candidate) {
            if (value < 0) throw std::invalid_argument("Smooth costs must be nonnegative");
            maximum = std::max(maximum, static_cast<long long>(value));
        }
        if (maximum * max_weight_ > MAX_ENERGY_TERM)
            throw std::overflow_error("Edge weight times smooth cost exceeds supported range");
        smooth_cost_storage_ = std::move(candidate);
        max_smooth_ = maximum;
        gco_->setSmoothCost(smooth_cost_storage_.data());
        smooth_func_ = py::function();
#if GCO_DEBUG
        std::cout << "[DEBUG] setSmoothCost called, pointer=" << smooth_cost_storage_.data() << std::endl;
#endif
    }

    // 设置指定标签对的平滑代价。
    //
    // Args:
    //     l1: 第一个标签索引。
    //     l2: 第二个标签索引。
    //     cost: 非负代价。
    //
    // Raises:
    //     std::out_of_range: 索引越界时。
    //     std::overflow_error: 超出原生代价安全范围时。
    //     std::runtime_error: 图处于求解状态时。
    void set_pair_smooth_cost(LabelID l1, LabelID l2, double cost) {
        check_idle();
        if (l1 < 0 || l1 >= num_labels_ || l2 < 0 || l2 >= num_labels_) {
            throw std::out_of_range("Label index out of bounds");
        }
        long long scaled = checked_cost(cost, SMOOTH_SCALE);
        if (scaled > MAX_ENERGY_TERM || scaled < -MAX_ENERGY_TERM) {
            throw std::overflow_error("Smooth cost too large after scaling");
        }
        if (scaled < 0 || scaled * max_weight_ > MAX_ENERGY_TERM)
            throw std::overflow_error("Smooth cost times edge weight exceeds supported range");
        if (!smooth_cost_storage_.empty()) {
            smooth_cost_storage_[static_cast<size_t>(l1) * num_labels_ + l2] = static_cast<int>(scaled);
            gco_->setSmoothCost(smooth_cost_storage_.data());
        } else {
            gco_->setSmoothCost(l1, l2, static_cast<int>(scaled));
        }
        smooth_func_ = py::function();
        max_smooth_ = std::max(max_smooth_, scaled);
#if GCO_DEBUG
        std::cout << "[DEBUG] setPairSmoothCost: (" << l1 << "," << l2 << ") cost="
                  << cost << " -> scaled=" << scaled << std::endl;
#endif
    }

    // 注册 Python 平滑代价回调。
    //
    // Args:
    //     func: 接收两个节点及两个标签的可调用对象。
    //
    // Raises:
    //     std::runtime_error: 图处于求解状态时。
    //
    // Notes:
    //     回调执行时获取 GIL；代价必须满足安全范围。
    void set_smooth_cost_function(py::function func) {
        check_idle();
        smooth_func_ = func;
        smooth_cost_storage_.clear();
        auto cpp_func = [](GCoptimization::SiteID s1, GCoptimization::SiteID s2,
                           GCoptimization::LabelID l1, GCoptimization::LabelID l2,
                           void* data) -> GCoptimization::EnergyTermType {
            GCOWrapper* self = static_cast<GCOWrapper*>(data);
            py::gil_scoped_acquire acquire;
            try {
                double val = self->smooth_func_(s1, s2, l1, l2).cast<double>();
                long long scaled = checked_cost(val, SMOOTH_SCALE);
                if (scaled > MAX_ENERGY_TERM || scaled < -MAX_ENERGY_TERM) {
                    throw std::overflow_error("Smooth cost too large after scaling");
                }
                if (scaled < 0 || scaled * self->max_weight_ > MAX_ENERGY_TERM)
                    throw std::overflow_error("Callback cost times edge weight exceeds supported range");
                return static_cast<GCoptimization::EnergyTermType>(scaled);
            } catch (const py::error_already_set&) {
                throw;
            }
        };
        gco_->setSmoothCost(cpp_func, this);
#if GCO_DEBUG
        std::cout << "[DEBUG] setSmoothCostFunction registered" << std::endl;
#endif
    }

    // 执行 alpha-expansion 图割优化。
    //
    // Args:
    //     max_num_iters: 原生迭代限制，-1 使用停止条件。
    //
    // Returns:
    //     优化后的总能量。
    //
    // Raises:
    //     py::value_error: 原生求解失败时。
    //     std::runtime_error: 图处于求解状态时。
    double expansion(int max_num_iters = -1) {
        BusyGuard guard(*this);
        try {
            GCoptimization::EnergyType e = gco_->expansion(max_num_iters);
            double energy = static_cast<double>(e) / UNARY_SCALE;
#if GCO_DEBUG
            std::cout << "[DEBUG] expansion completed, raw energy=" << e
                      << ", scaled energy=" << energy << std::endl;
#endif
            return energy;
        } catch (const py::error_already_set&) {
            throw;
        } catch (const GCException& e) {
            throw py::value_error(std::string("GCException in expansion: ") + e.message);
        } catch (const std::exception& e) {
            throw py::value_error(std::string("std::exception in expansion: ") + e.what());
        } catch (...) {
            throw py::value_error("expansion unknown error");
        }
    }

    // 针对指定标签执行一次扩展操作。
    //
    // Args:
    //     label: 目标标签索引。
    //
    // Returns:
    //     原生扩展操作的布尔结果。
    //
    // Raises:
    //     std::out_of_range: 索引越界时。
    //     std::runtime_error: 图处于求解状态时。
    bool expansion_on_alpha(LabelID label) {
        BusyGuard guard(*this);
        if (label < 0 || label >= num_labels_) {
            throw std::out_of_range("Label index out of bounds");
        }
        bool result = gco_->alpha_expansion(label);
#if GCO_DEBUG
        std::cout << "[DEBUG] expansion_on_alpha(" << label << ") returned " << result << std::endl;
#endif
        return result;
    }

    // 执行 alpha-beta swap 图割优化。
    //
    // Args:
    //     max_num_iters: 原生迭代限制，-1 使用停止条件。
    //
    // Returns:
    //     优化后的总能量。
    //
    // Raises:
    //     py::value_error: 原生求解失败时。
    //     std::runtime_error: 图处于求解状态时。
    double swap(int max_num_iters = -1) {
        BusyGuard guard(*this);
        try {
            GCoptimization::EnergyType e = gco_->swap(max_num_iters);
            double energy = static_cast<double>(e) / UNARY_SCALE;
#if GCO_DEBUG
            std::cout << "[DEBUG] swap completed, raw energy=" << e
                      << ", scaled energy=" << energy << std::endl;
#endif
            return energy;
        } catch (const py::error_already_set&) {
            throw;
        } catch (const GCException& e) {
            throw py::value_error(std::string("GCException in swap: ") + e.message);
        } catch (const std::exception& e) {
            throw py::value_error(std::string("std::exception in swap: ") + e.what());
        } catch (...) {
            throw py::value_error("swap unknown error");
        }
    }

    // 针对两个标签执行一次交换操作。
    //
    // Args:
    //     l1: 第一个标签索引。
    //     l2: 第二个标签索引。
    //
    // Raises:
    //     std::out_of_range: 索引越界时。
    //     std::runtime_error: 图处于求解状态时。
    void alpha_beta_swap(LabelID l1, LabelID l2) {
        BusyGuard guard(*this);
        if (l1 < 0 || l1 >= num_labels_ || l2 < 0 || l2 >= num_labels_) {
            throw std::out_of_range("Label index out of bounds");
        }
        gco_->alpha_beta_swap(l1, l2);
#if GCO_DEBUG
        std::cout << "[DEBUG] alpha_beta_swap(" << l1 << "," << l2 << ") executed" << std::endl;
#endif
    }

    // 计算当前标签的总能量。
    //
    // Returns:
    //     当前总能量。
    //
    // Raises:
    //     std::runtime_error: 图处于求解状态时。
    double compute_energy() {
        BusyGuard guard(*this);
        GCoptimization::EnergyType e = gco_->compute_energy();
        return static_cast<double>(e) / UNARY_SCALE;
    }

    // 计算当前标签的一元能量。
    //
    // Returns:
    //     当前一元能量。
    //
    // Raises:
    //     std::runtime_error: 图处于求解状态时。
    double compute_data_energy() {
        BusyGuard guard(*this);
        GCoptimization::EnergyType e = gco_->giveDataEnergy();
        return static_cast<double>(e) / UNARY_SCALE;
    }

    // 计算当前标签的平滑能量。
    //
    // Returns:
    //     当前平滑能量。
    //
    // Raises:
    //     std::runtime_error: 图处于求解状态时。
    double compute_smooth_energy() {
        BusyGuard guard(*this);
        GCoptimization::EnergyType e = gco_->giveSmoothEnergy();
        return static_cast<double>(e) / SMOOTH_SCALE;
    }

    // 查询指定节点的当前标签。
    //
    // Args:
    //     site: 节点索引。
    //
    // Returns:
    //     节点当前标签。
    //
    // Raises:
    //     std::out_of_range: 索引越界时。
    LabelID get_label_at_site(SiteID site) {
        if (site < 0 || site >= num_sites_) {
            throw std::out_of_range("Site index out of bounds");
        }
        return gco_->whatLabel(site);
    }

    // 导出所有节点的当前标签。
    //
    // Returns:
    //     独立的一维标签数组。
    py::array_t<LabelID> get_labels() {
        py::array_t<LabelID> labels(static_cast<size_t>(num_sites_));
        py::buffer_info buf = labels.request();
        LabelID* data = static_cast<LabelID*>(buf.ptr);
        gco_->whatLabel(0, num_sites_, data);
        return labels;
    }

    // 设置指定节点的标签。
    //
    // Args:
    //     site: 节点索引。
    //     label: 标签索引。
    //
    // Raises:
    //     std::out_of_range: 索引越界时。
    //     std::runtime_error: 图处于求解状态时。
    void init_label_at_site(SiteID site, LabelID label) {
        check_idle();
        if (site < 0 || site >= num_sites_ || label < 0 || label >= num_labels_) {
            throw std::out_of_range("Site or label index out of bounds");
        }
        gco_->setLabel(site, label);
    }

    // 获取节点数。
    //
    // Returns:
    //     节点数量。
    SiteID num_sites() const { return num_sites_; }
    // 获取标签数。
    //
    // Returns:
    //     标签数量。
    LabelID num_labels() const { return num_labels_; }

private:
    bool busy_ = false;
    // 检查原生图没有处于求解或回调重入状态。
    //
    // Raises:
    //     std::runtime_error: 图处于求解状态时。
    void check_idle() const {
        if (busy_) throw std::runtime_error("GCO graph cannot be mutated or solved recursively during a callback");
    }
    // 通过 RAII 管理图求解忙碌状态。
    struct BusyGuard {
        GCOWrapper& owner;
        // 检查图空闲并设置忙碌状态。
        //
        // Args:
        //     g: 受保护的图对象。
        //
        // Raises:
        //     std::runtime_error: 图处于求解状态时。
        explicit BusyGuard(GCOWrapper& g): owner(g) { owner.check_idle(); owner.busy_ = true; }
        // 离开作用域时恢复图空闲状态。
        ~BusyGuard() { owner.busy_ = false; }
        // 禁止复制忙碌状态守卫。
        BusyGuard(const BusyGuard&) = delete;
        // 禁止复制赋值忙碌状态守卫。
        BusyGuard& operator=(const BusyGuard&) = delete;
    };
    // 检查边权及与最大平滑代价的乘积。
    //
    // Args:
    //     weight: 整数边权。
    //
    // Raises:
    //     std::invalid_argument: 输入形状、类型或参数无效时。
    //     std::overflow_error: 超出原生代价安全范围时。
    void check_weight(long long weight) const {
        if (weight < 0) throw std::invalid_argument("Edge weight must be nonnegative");
        if (weight * max_smooth_ > MAX_ENERGY_TERM)
            throw std::overflow_error("Edge weight times smooth cost exceeds supported range");
    }
    long long max_weight_ = 1, max_smooth_ = 1;
    std::set<std::pair<SiteID,SiteID>> edges_;
    GCoptimizationGeneralGraph* gco_ = nullptr;
    SiteID num_sites_ = 0;
    LabelID num_labels_ = 0;
    py::function smooth_func_;                      // 保持 Python 回调的生命周期
    std::vector<int> data_cost_storage_;            // 持久保存一元代价
    std::vector<int> smooth_cost_storage_;          // 持久保存平滑代价
};

// -----------------------------------------------------------------------------
// 规则网格邻接边生成工具。
// -----------------------------------------------------------------------------
// 生成二维网格的垂直和水平邻接边。
//
// Args:
//     height: 正整数高度。
//     width: 正整数宽度。
//
// Returns:
//     形状为 (M, 2) 的零基边索引数组。
//
// Raises:
//     std::invalid_argument: 输入形状、类型或参数无效时。
//     std::overflow_error: 超出原生代价安全范围时。
py::array_t<GCoptimization::SiteID> get_images_edges_vh(int height, int width) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("Height and width must be positive");
    }
    if (static_cast<long long>(height) * width > std::numeric_limits<int>::max())
        throw std::overflow_error("Grid has too many sites");
    size_t edge_count = static_cast<size_t>(height - 1) * width + static_cast<size_t>(height) * (width - 1);
    std::vector<size_t> shape = {edge_count, 2};
    py::array_t<GCoptimization::SiteID> result(shape);
    auto buf = result.mutable_unchecked<2>();

    size_t idx = 0;
    for (int i = 0; i < height - 1; ++i)
        for (int j = 0; j < width; ++j) {
            int from = i * width + j;
            int to = (i + 1) * width + j;
            buf(idx, 0) = from;
            buf(idx, 1) = to;
            ++idx;
        }
    for (int i = 0; i < height; ++i)
        for (int j = 0; j < width - 1; ++j) {
            int from = i * width + j;
            int to = i * width + j + 1;
            buf(idx, 0) = from;
            buf(idx, 1) = to;
            ++idx;
        }

#if GCO_DEBUG
    std::cout << "[DEBUG] get_images_edges_vh: height=" << height << ", width=" << width
              << ", edges=" << edge_count << std::endl;
#endif
    return result;
}

// 生成二维网格的两个对角方向邻接边。
//
// Args:
//     height: 至少为 2 的高度。
//     width: 至少为 2 的宽度。
//
// Returns:
//     形状为 (M, 2) 的零基边索引数组。
//
// Raises:
//     std::invalid_argument: 输入形状、类型或参数无效时。
//     std::overflow_error: 超出原生代价安全范围时。
py::array_t<GCoptimization::SiteID> get_images_edges_diag(int height, int width) {
    if (height <= 1 || width <= 1) {
        throw std::invalid_argument("Height and width must be at least 2 for diagonal edges");
    }
    if (static_cast<long long>(height) * width > std::numeric_limits<int>::max())
        throw std::overflow_error("Grid has too many sites");
    size_t edge_count = 2 * static_cast<size_t>(height - 1) * (width - 1);
    std::vector<size_t> shape = {edge_count, 2};
    py::array_t<GCoptimization::SiteID> result(shape);
    auto buf = result.mutable_unchecked<2>();

    size_t idx = 0;
    for (int i = 0; i < height - 1; ++i)
        for (int j = 0; j < width - 1; ++j) {
            int from = i * width + j;
            int to = (i + 1) * width + j + 1;
            buf(idx, 0) = from;
            buf(idx, 1) = to;
            ++idx;
        }
    for (int i = 0; i < height - 1; ++i)
        for (int j = 0; j < width - 1; ++j) {
            int from = i * width + j + 1;
            int to = (i + 1) * width + j;
            buf(idx, 0) = from;
            buf(idx, 1) = to;
            ++idx;
        }

#if GCO_DEBUG
    std::cout << "[DEBUG] get_images_edges_diag: height=" << height << ", width=" << width
              << ", edges=" << edge_count << std::endl;
#endif
    return result;
}

// -----------------------------------------------------------------------------
// Python 原生模块导出。
// -----------------------------------------------------------------------------
PYBIND11_MODULE(gco, m) {
    m.doc() = "GCO 多标签能量最小化原生模块。";
    py::register_local_exception_translator([](std::exception_ptr p) {
        try { if (p) std::rethrow_exception(p); }
        catch (const GCException& e) { PyErr_SetString(PyExc_ValueError, e.message); }
    });

    py::class_<GCOWrapper>(m, "GCO", R"doc(管理原生 GCoptimizationGeneralGraph 及其代价缓冲区。

Notes:
    禁止复制，保留 Python 回调和原生代价存储的生命周期。)doc")
        .def(py::init<GCoptimization::SiteID, GCoptimization::LabelID>(),
             py::arg("num_sites"), py::arg("num_labels"), R"doc(构造指定规模的原生图。

Args:
    num_sites: 正整数节点数。
    num_labels: 至少两个标签。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 创建原生图失败时。)doc")
        .def("set_data_cost", &GCOWrapper::set_data_cost, py::arg("unary"), R"doc(设置所有节点的一元代价。

Args:
    unary: (节点数, 标签数) 代价数组。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 图处于求解状态时。

Notes:
    代价缓冲区由包装对象持有。)doc")
        .def("set_site_data_cost", &GCOWrapper::set_site_data_cost,
             py::arg("site"), py::arg("label"), py::arg("cost"), R"doc(设置单个节点与标签的一元代价。

Args:
    site: 节点索引。
    label: 标签索引。
    cost: 代价值。

Raises:
    IndexError: 索引越界时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("set_neighbor_pair", &GCOWrapper::set_neighbor_pair,
             py::arg("site1"), py::arg("site2"), py::arg("weight"), R"doc(添加一条带权边。

Args:
    site1: 较小节点索引。
    site2: 较大节点索引。
    weight: 非负边权。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("set_all_neighbors", &GCOWrapper::set_all_neighbors,
             py::arg("sites1"), py::arg("sites2"), py::arg("weights"), R"doc(验证并批量添加图边。

Args:
    sites1: 较小端点索引数组。
    sites2: 较大端点索引数组。
    weights: 等长非负边权数组。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("set_smooth_cost", &GCOWrapper::set_smooth_cost, py::arg("smooth"), R"doc(设置标签间共享平滑代价。

Args:
    smooth: (标签数, 标签数) 非负代价数组。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("set_pair_smooth_cost", &GCOWrapper::set_pair_smooth_cost,
             py::arg("label1"), py::arg("label2"), py::arg("cost"), R"doc(设置指定标签对的平滑代价。

Args:
    label1: 第一个标签索引。
    label2: 第二个标签索引。
    cost: 非负代价。

Raises:
    IndexError: 索引越界时。
    OverflowError: 超出原生代价安全范围时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("set_smooth_cost_function", &GCOWrapper::set_smooth_cost_function, py::arg("func"), R"doc(注册 Python 平滑代价回调。

Args:
    func: 接收两个节点及两个标签的可调用对象。

Raises:
    RuntimeError: 图处于求解状态时。

Notes:
    回调执行时获取 GIL；代价必须满足安全范围。)doc")
        .def("expansion", &GCOWrapper::expansion, py::arg("max_num_iters") = -1, R"doc(执行 alpha-expansion 图割优化。

Args:
    max_num_iters: 原生迭代限制，-1 使用停止条件。

Returns:
    优化后的总能量。

Raises:
    ValueError: 原生求解失败时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("expansion_on_alpha", &GCOWrapper::expansion_on_alpha, py::arg("label"), R"doc(针对指定标签执行一次扩展操作。

Args:
    label: 目标标签索引。

Returns:
    原生扩展操作的布尔结果。

Raises:
    IndexError: 索引越界时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("swap", &GCOWrapper::swap, py::arg("max_num_iters") = -1, R"doc(执行 alpha-beta swap 图割优化。

Args:
    max_num_iters: 原生迭代限制，-1 使用停止条件。

Returns:
    优化后的总能量。

Raises:
    ValueError: 原生求解失败时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("alpha_beta_swap", &GCOWrapper::alpha_beta_swap, py::arg("label1"), py::arg("label2"), R"doc(针对两个标签执行一次交换操作。

Args:
    label1: 第一个标签索引。
    label2: 第二个标签索引。

Raises:
    IndexError: 索引越界时。
    RuntimeError: 图处于求解状态时。)doc")
        .def("compute_energy", &GCOWrapper::compute_energy, R"doc(计算当前标签的总能量。

Returns:
    当前总能量。

Raises:
    RuntimeError: 图处于求解状态时。)doc")
        .def("compute_data_energy", &GCOWrapper::compute_data_energy, R"doc(计算当前标签的一元能量。

Returns:
    当前一元能量。

Raises:
    RuntimeError: 图处于求解状态时。)doc")
        .def("compute_smooth_energy", &GCOWrapper::compute_smooth_energy, R"doc(计算当前标签的平滑能量。

Returns:
    当前平滑能量。

Raises:
    RuntimeError: 图处于求解状态时。)doc")
        .def("get_label_at_site", &GCOWrapper::get_label_at_site, py::arg("site"), R"doc(查询指定节点的当前标签。

Args:
    site: 节点索引。

Returns:
    节点当前标签。

Raises:
    IndexError: 索引越界时。)doc")
        .def("get_labels", &GCOWrapper::get_labels, R"doc(导出所有节点的当前标签。

Returns:
    独立的一维标签数组。)doc")
        .def("init_label_at_site", &GCOWrapper::init_label_at_site, py::arg("site"), py::arg("label"), R"doc(设置指定节点的标签。

Args:
    site: 节点索引。
    label: 标签索引。

Raises:
    IndexError: 索引越界时。
    RuntimeError: 图处于求解状态时。)doc")
        .def_property_readonly("num_sites", &GCOWrapper::num_sites, R"doc(获取节点数。

Returns:
    节点数量。)doc")
        .def_property_readonly("num_labels", &GCOWrapper::num_labels, R"doc(获取标签数。

Returns:
    标签数量。)doc");

    m.def("get_images_edges_vh", &get_images_edges_vh, py::arg("height"), py::arg("width"), R"doc(生成二维网格的垂直和水平邻接边。

Args:
    height: 正整数高度。
    width: 正整数宽度。

Returns:
    形状为 (M, 2) 的零基边索引数组。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。)doc");
    m.def("get_images_edges_diag", &get_images_edges_diag, py::arg("height"), py::arg("width"), R"doc(生成二维网格的两个对角方向邻接边。

Args:
    height: 至少为 2 的高度。
    width: 至少为 2 的宽度。

Returns:
    形状为 (M, 2) 的零基边索引数组。

Raises:
    ValueError: 输入形状、类型或参数无效时。
    OverflowError: 超出原生代价安全范围时。)doc");
}
