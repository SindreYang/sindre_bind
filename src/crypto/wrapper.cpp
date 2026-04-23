#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <exception>
#include "include/crypto.h"

namespace py = pybind11;

// 异常转换（pybind11 3.0+ 适配）
void translate_exception(std::exception_ptr e_ptr) {
    try {
        if (e_ptr) std::rethrow_exception(e_ptr);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
}

PYBIND11_MODULE(crypto, m) {
    m.doc() = "AI密码学模块";
    py::register_exception_translator(translate_exception);


    py::class_<Crypto>(m, "Crypto")
        .def(py::init<const std::string&>(), py::arg("key") = "")
        .def("encrypt_memory", [](Crypto& self, py::bytes data) {
             std::string bin = py::cast<std::string>(data);
             return py::bytes(self.encrypt_memory(bin));
         })
        .def("decrypt_memory", [](Crypto& self, py::bytes data) {
             std::string bin = py::cast<std::string>(data);
             return py::bytes(self.decrypt_memory(bin));
         })
        .def("encrypt_file", &Crypto::encrypt_file)
        .def("decrypt_file", &Crypto::decrypt_file)
        .def("is_encrypted_file", &Crypto::is_encrypted_file)
        .def("auto_process_file", &Crypto::auto_process_file);
}