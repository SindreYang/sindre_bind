// Adapter only: inference and lattice are the original DenseCRF implementation.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <densecrf.h>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
namespace py = pybind11;
using NumpyFloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

class Model {
    int n_, c_;
    std::unique_ptr<::DenseCRF> core_;
    static int dimension(py::ssize_t n) {
        if (n <= 0 || n > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid dimensions");
        return static_cast<int>(n);
    }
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
    Model(py::ssize_t n, py::ssize_t c) : n_(dimension(n)), c_(dimension(c)) {
        if (static_cast<long long>(n_)*c_ > std::numeric_limits<int>::max())
            throw std::invalid_argument("Model dimensions overflow");
        core_ = std::make_unique<::DenseCRF>(n_,c_);
    }
    void set_unary(const NumpyFloatArray& unary) { core_->setUnaryEnergy(matrix(unary,false)); }
    void add_features(const NumpyFloatArray& f, float weight) {
        if (!std::isfinite(weight)) throw std::invalid_argument("Weight must be finite");
        auto m = matrix(f,true);
        core_->addPairwiseEnergy(m,new PottsCompatibility(weight),DIAG_KERNEL,NORMALIZE_SYMMETRIC);
    }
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
    py::class_<Model>(m,"DenseCRF")
        .def(py::init<py::ssize_t,py::ssize_t>(),py::arg("num_points"),py::arg("num_classes"))
        .def("set_unary",&Model::set_unary,py::arg("unary"))
        .def("add_features",&Model::add_features,py::arg("features"),py::arg("weight")=1.0f)
        .def("inference",&Model::inference,py::arg("iterations")=5);
}
