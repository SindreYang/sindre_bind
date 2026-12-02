// DenseCRF 原生适配层：保留原始均值场和晶格算法，负责数组验证及资源所有权。
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <densecrf.h>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
namespace py = pybind11;
using NumpyFloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

// 管理固定点数和类别数的原生模型，独占底层资源。
class Model {
    int n_, c_;
    std::unique_ptr<::DenseCRF> core_;
    // 检查维度能否安全转换为原生有符号整数。
    // Args:
    //   n: 待验证的维度。
    // Returns:
    //   正 int 维度。
    static int dimension(py::ssize_t n) {
        if (n <= 0 || n > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid dimensions");
        return static_cast<int>(n);
    }
    // 校验并转换输入至 DenseCRF 所需的列主序矩阵。
    // Args:
    //   data: Python 二维数组。
    //   features: 是否启用晶格特征范围校验。
    // Returns:
    //   独立的原生矩阵。
    MatrixXf matrix(const NumpyFloatArray& data, bool features) const {
        if (data.ndim() != 2 || data.shape(0) != n_ ||
            data.shape(1) <= 0 || (!features && data.shape(1) != c_))
            throw std::invalid_argument("Invalid array shape");
        int d = dimension(data.shape(1));
        // Lattice uses signed int offsets and short keys; conservative range guard.
        if (features && (d >= 32767 || (static_cast<long long>(n_)+16)*(d+1LL) > 1073741823LL))
            throw std::invalid_argument("Feature dimensions exceed lattice range");
        MatrixXf out(d, n_);
        const auto a = data.unchecked<2>();
        for (int i=0; i<n_; ++i)
            for (int j=0; j<d; ++j) {
                float x = a(i,j);
                if (!std::isfinite(x) || (features && std::abs(x) > 10000.0f/(d+1)))
                    throw std::invalid_argument("Nonfinite value or feature exceeds safe lattice range");
                out(j,i) = x;
            }
        return out;
    }
public:
    // 创建固定点数和类别数的模型。
    // Args:
    //   n: 点数。
    //   c: 类别数。
    Model(py::ssize_t n, py::ssize_t c) : n_(dimension(n)), c_(dimension(c)) {
        if (static_cast<long long>(n_)*c_ > std::numeric_limits<int>::max())
            throw std::invalid_argument("Model dimensions overflow");
        core_ = std::make_unique<::DenseCRF>(n_,c_);
    }
    // 设置一元能量；unary 为 (N, C) 数组。
    // Args:
    //   unary: 各点各类别的能量。
    void set_unary(const NumpyFloatArray& unary) { core_->setUnaryEnergy(matrix(unary,false)); }
    // 添加 Potts 成对势。
    // Args:
    //   f: (N, D) 特征。
    //   weight: 有限兼容性权重。
    void add_features(const NumpyFloatArray& f, float weight) {
        if (!std::isfinite(weight)) throw std::invalid_argument("Weight must be finite");
        auto m = matrix(f,true);
        core_->addPairwiseEnergy(m,new PottsCompatibility(weight),DIAG_KERNEL,NORMALIZE_SYMMETRIC);
    }
    // 执行均值场推理。
    // Args:
    //   iterations: 非负迭代次数。
    // Returns:
    //   (N, C) 概率数组。
    py::array_t<float> inference(int iterations) const {
        if (iterations < 0) throw std::invalid_argument("Iterations must be nonnegative");
        // Retain GIL until same-instance thread-safety has been audited.
        MatrixXf q = core_->inference(iterations);
        py::array_t<float> out({n_,c_});
        auto a=out.mutable_unchecked<2>();
        for (int i=0;i<n_;++i)
            for (int j=0;j<c_;++j) {
                float v=q(j,i);
                if (!std::isfinite(v)) throw std::runtime_error("Nonfinite inference result");
                a(i,j)=v;
            }
        return out;
    }
};
PYBIND11_MODULE(_densecrf,m) {
    m.doc() = "全连接条件随机场原生均值场推理模块。";
    py::class_<Model>(m,"DenseCRF","固定点数及类别数的全连接条件随机场模型。")
        .def(py::init<py::ssize_t,py::ssize_t>(),py::arg("num_points"),py::arg("num_classes"),
             R"doc(创建模型。
Args:
    num_points: 正整数点数。
    num_classes: 正整数类别数。
Raises:
    ValueError: 维度非法或乘积溢出。
)doc")
        .def("set_unary",&Model::set_unary,py::arg("unary"),
             R"doc(设置一元能量。
Args:
    unary: 形状为 (N, C) 的有限浮点能量。
Raises:
    ValueError: 形状或数值非法。
)doc")
        .def("add_features",&Model::add_features,py::arg("features"),py::arg("weight")=1.0f,
             R"doc(添加 Potts 成对势。
Args:
    features: 形状为 (N, D) 的有限浮点特征。
    weight: 有限兼容性权重，默认 1。
Raises:
    ValueError: 特征超出晶格范围或权重非法。
)doc")
        .def("inference",&Model::inference,py::arg("iterations")=5,
             R"doc(执行均值场推理。
Args:
    iterations: 非负迭代次数，默认 5。
Returns:
    形状为 (N, C) 的 float32 概率数组。
Raises:
    ValueError: 迭代次数非法。
    RuntimeError: 推理产生非有限值。
)doc");
}
