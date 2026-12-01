"""Prepare pinned upstream sources and apply narrowly scoped safety patches.

This is an experimental source-build path, not part of the default wheel.
No algorithm is reimplemented. Patch anchors must match exactly once.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import shutil

SOURCES = {
    "densecrf": ("https://github.com/lucasb-eyer/pydensecrf.git", "2723c7fa4f2ead16ae1ce3d8afe977724bb8f87f"),
    "instant_meshes": ("https://github.com/greenbrettmichael/pyinstantmeshes.git", "52f00b746fae4a7d3cf48236b24e382dd30e4470"),
    "xatlas": ("https://github.com/mworchel/xatlas-python.git", "64bbecad2db3e01767d28f8ad6f41f6fbdb04db3"),
    "lkh": ("https://github.com/fikisipi/elkai.git", "dbdd81256410d8c790b95459d07eaf6227f0e620"),
}

def replace(path, old, new):
    data = path.read_text(encoding="utf-8")
    if data.count(old) != 1:
        raise RuntimeError(f"Patch anchor does not match exactly once: {path}: {old[:80]!r}")
    path.write_text(data.replace(old, new, 1), encoding="utf-8")

def patch_densecrf(root):
    replace(root / "pyproject.toml", '"Cython==0.29.36"', '"Cython>=3.1,<4"')
    replace(root / "setup.py", "setup_requires=['cython==0.29.36'],", "")
    p = root / "setup.py"
    replace(p, "cythonize(['pydensecrf/eigen.pyx', 'pydensecrf/densecrf.pyx'])",
        "cythonize(['pydensecrf/eigen.pyx', 'pydensecrf/densecrf.pyx'], force=True, compiler_directives={'language_level': 3})")
    p = root / "pydensecrf/densecrf.pyx"
    replace(p, "from numbers import Number", "from numbers import Number\nimport numpy as np")
    replace(p, "            self._this = new c_DenseCRF(nvar, nlabels)",
        "            if nvar <= 0 or nlabels <= 0 or nvar * <long long>nlabels > 2147483647:\n"
        "                raise ValueError('Invalid DenseCRF dimensions')\n"
        "            self._this = new c_DenseCRF(nvar, nlabels)")
    replace(p, "        self._this.addPairwiseEnergy(eigen.c_matrixXf(features), _labelcomp(compat), kernel, normalization)",
        "        if features.shape[0] <= 0 or not np.isfinite(np.asarray(features)).all():\n"
        "            raise ValueError('Features must be nonempty and finite')\n"
        "        if not np.isfinite(np.asarray(compat)).all():\n"
        "            raise ValueError('Compatibility must be finite')\n"
        "        if not isinstance(compat, Number) and np.shape(compat) not in ((self._nlabel,), (self._nlabel, self._nlabel)):\n"
        "            raise ValueError('Invalid label compatibility dimensions')\n"
        "        self._this.addPairwiseEnergy(eigen.c_matrixXf(features), _labelcomp(compat), kernel, normalization)")
    replace(p, "        if f is None:\n            self._this.setUnaryEnergy(eigen.c_matrixXf(u))",
        "        if not np.isfinite(np.asarray(u)).all():\n"
        "            raise ValueError('Unary energy must be finite')\n"
        "        if f is None:\n            self._this.setUnaryEnergy(eigen.c_matrixXf(u))")
    replace(p, "        return eigen.MatrixXf().wrap(self._this.inference(niter))",
        "        if niter < 0:\n            raise ValueError('Iterations must be nonnegative')\n"
        "        return eigen.MatrixXf().wrap(self._this.inference(niter))")
    replace(p, "            self._this = self._this2d = new c_DenseCRF2D(w, h, nlabels)",
        "            if w <= 0 or h <= 0 or nlabels <= 0 or <long long>w * h > 2147483647 // nlabels:\n"
        "                raise ValueError('Invalid DenseCRF2D dimensions')\n"
        "            self._this = self._this2d = new c_DenseCRF2D(w, h, nlabels)")

def patch_xatlas(root):
    p = root / "src/atlas.cpp"
    replace(p, "#include <array>", "#include <array>\n#include <cmath>\n#include <limits>")
    replace(p, "    m_atlas = xatlas::Create();",
        "    m_atlas = xatlas::Create();\n    if (!m_atlas) throw std::bad_alloc();")
    replace(p, "    // Fill the mesh declaration\n    xatlas::MeshDecl meshDecl;",
        """    if (!positions.shape(0) || !indices.shape(0) ||
        positions.shape(0) > std::numeric_limits<uint32_t>::max() ||
        indices.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Invalid mesh size");
    for (py::ssize_t i = 0; i < positions.size(); ++i)
        if (!std::isfinite(positions.data()[i]))
            throw std::invalid_argument("Non-finite position");
    for (py::ssize_t i = 0; i < indices.size(); ++i)
        if (indices.data()[i] >= static_cast<uint32_t>(positions.shape(0)))
            throw std::invalid_argument("Index out of range");
    if (normals)
        for (py::ssize_t i = 0; i < normals->size(); ++i)
            if (!std::isfinite(normals->data()[i])) throw std::invalid_argument("Non-finite normal");
    if (uvs)
        for (py::ssize_t i = 0; i < uvs->size(); ++i)
            if (!std::isfinite(uvs->data()[i])) throw std::invalid_argument("Non-finite UV");
    // Fill the mesh declaration
    xatlas::MeshDecl meshDecl;""")
    replace(p, "    // Fill the mesh declaration\n    xatlas::UvMeshDecl meshDecl;",
        """    if (!uvs.shape(0) || !indices.shape(0) ||
        uvs.shape(0) > std::numeric_limits<uint32_t>::max() ||
        indices.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Invalid UV mesh size");
    for (py::ssize_t i = 0; i < uvs.size(); ++i)
        if (!std::isfinite(uvs.data()[i]))
            throw std::invalid_argument("Non-finite UV");
    for (py::ssize_t i = 0; i < indices.size(); ++i)
        if (indices.data()[i] >= static_cast<uint32_t>(uvs.shape(0)))
            throw std::invalid_argument("Index out of range");
    // Fill the mesh declaration
    xatlas::UvMeshDecl meshDecl;""")
    replace(p, "    if (verbose)\n    {", "    if (verbose && m_atlas->atlasCount && m_atlas->utilization)\n    {")
    replace(p, "    py::array_t<std::uint32_t> mapping(py::array::ShapeContainer{mesh.vertexCount});",
        "    if (!m_atlas->width || !m_atlas->height || !mesh.vertexArray || !mesh.indexArray)\n"
        "        throw std::runtime_error(\"Atlas output unavailable\");\n"
        "    py::array_t<std::uint32_t> mapping(py::array::ShapeContainer{mesh.vertexCount});")
    replace(p, "    size_t offset = m_atlas->width * m_atlas->height * index;",
        "    size_t offset = static_cast<size_t>(m_atlas->width) * m_atlas->height * index;")
    replace(p, "                auto color = chartColors[chartIndex];",
        "                if (chartIndex >= chartColors.size()) throw std::runtime_error(\"Invalid chart index\");\n"
        "                auto color = chartColors[chartIndex];")

def patch_instant(root):
    p = root / "src/bindings.cpp"
    replace(p, "#include <fstream>", "#include <fstream>\n#include <cmath>\n#include <limits>\n#include <iomanip>\n#include <locale>")
    replace(p, "    // Write vertices\n", "    out.imbue(std::locale::classic());\n    out << std::setprecision(std::numeric_limits<float>::max_digits10);\n    // Write vertices\n")
    replace(p, "    out.close();", "    out.close();\n    if (!out) throw std::runtime_error(\"Failed to write temporary mesh\");")
    replace(p, "    // Create temporary files with RAII cleanup",
        """    if (v_info.shape[0] < 3 || f_info.shape[0] < 1 ||
        v_info.shape[0] > std::numeric_limits<int>::max() ||
        f_info.shape[0] > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid mesh size");
    auto v = vertices.unchecked<2>();
    auto f = faces.unchecked<2>();
    for (py::ssize_t i = 0; i < v.shape(0); ++i)
        for (py::ssize_t j = 0; j < 3; ++j)
            if (!std::isfinite(v(i,j))) throw std::invalid_argument("Non-finite vertex");
    for (py::ssize_t i = 0; i < f.shape(0); ++i)
        for (py::ssize_t j = 0; j < f.shape(1); ++j) {
            if (f(i,j) < 0 || f(i,j) >= v.shape(0))
                throw std::invalid_argument("Index out of range");
            for (py::ssize_t k = 0; k < j; ++k)
                if (f(i,j) == f(i,k)) throw std::invalid_argument("Repeated face index");
        }
    if (!std::isfinite(target_edge_length) || !std::isfinite(crease_angle) ||
        smooth_iterations < 0 || knn_points < 1 ||
        (rosy != 4 && rosy != 6) || (posy != 3 && posy != 4))
        throw std::invalid_argument("Invalid remeshing options");
    // Create temporary files with RAII cleanup""")

def patch_instant_memory(vendor):
    # Keep upstream batch processing; change only its data I/O boundaries.
    root = vendor / "external/instant-meshes/src"
    replace(root / "batch.h", "bool dominant, bool deterministic);",
        "bool dominant, bool deterministic, MatrixXu *input_faces = nullptr, MatrixXf *input_vertices = nullptr, MatrixXu *output_faces = nullptr, MatrixXf *output_vertices = nullptr);")
    p = root / "batch.cpp"
    replace(p, "bool pure_quad, bool deterministic) {",
        "bool pure_quad, bool deterministic, MatrixXu *input_faces, MatrixXf *input_vertices, MatrixXu *output_faces, MatrixXf *output_vertices) {")
    replace(p, '#include "bvh.h"', '#include "bvh.h"\n#include <memory>\n#include <limits>\n#include <cmath>')
    replace(p, "    BVH *bvh = nullptr;", "    std::unique_ptr<BVH> bvh;")
    replace(p, "    load_mesh_or_pointcloud(input, F, V, N);",
        "    if (input_faces && input_vertices) { F.swap(*input_faces); V.swap(*input_vertices); }\n"
        "    else load_mesh_or_pointcloud(input, F, V, N);")
    replace(p, "bvh = new BVH(&F, &V, &N, stats.mAABB);",
        "bvh.reset(new BVH(&F, &V, &N, stats.mAABB));")
    replace(p, "generate_adjacency_matrix_pointcloud(V, N, bvh, stats, knn_points, deterministic)",
        "generate_adjacency_matrix_pointcloud(V, N, bvh.get(), stats, knn_points, deterministic)")
    replace(p, "bvh = new BVH(&mRes.F(), &mRes.V(), &mRes.N(), stats.mAABB);",
        "bvh.reset(new BVH(&mRes.F(), &mRes.V(), &mRes.N(), stats.mAABB));")
    replace(p, "crease_out, true, pure_quad, bvh, smooth_iter);",
        "crease_out, true, pure_quad, bvh.get(), smooth_iter);")
    replace(p, "vertex_count = V.cols() / 16;", "vertex_count = std::max(1, static_cast<int>(V.cols() / 16));")
    replace(p, "        face_count = stats.mSurfaceArea / face_area;",
        """        double target = static_cast<double>(stats.mSurfaceArea) / face_area;
        if (!std::isfinite(target) || target > std::numeric_limits<int>::max() || target < 1)
            throw std::invalid_argument("Target edge length produces invalid face count");
        face_count = static_cast<int>(target);""")
    replace(p, "        face_count = posy == 4 ? vertex_count : (vertex_count * 2);",
        """        if (posy != 4 && vertex_count > std::numeric_limits<int>::max()/2)
            throw std::invalid_argument("Target vertex count overflows");
        face_count = posy == 4 ? vertex_count : (vertex_count * 2);""")
    replace(p, '    cout << "Output mesh goals (approximate)" << endl;',
        """    if (!std::isfinite(scale) || scale <= 0 || face_count <= 0)
        throw std::invalid_argument("Invalid target sizing");
    cout << "Output mesh goals (approximate)" << endl;""")
    replace(p, """    write_mesh(output, F_extr, O_extr, MatrixXf(), Nf_extr);
    if (bvh)
        delete bvh;""",
        """    if (output_faces && output_vertices) { output_faces->swap(F_extr); output_vertices->swap(O_extr); }
    else write_mesh(output, F_extr, O_extr, MatrixXf(), Nf_extr);""")
    p = vendor / "src/bindings.cpp"
    replace(p, "#include <locale>", "#include <locale>\n#include <vector>")
    source = p.read_text(encoding="utf-8")
    i = source.index("    // Create temporary files with RAII cleanup")
    end = "    return read_temp_mesh(output_file.path);"
    j = source.index(end, i) + len(end)
    source = source[:i] + """    // Match upstream OBJ loader vertex order and quad split in memory.
    if (f.shape(0) > std::numeric_limits<int>::max()/6)
        throw std::invalid_argument("Too many face corners");
    if (target_vertex_count == 0 || target_face_count == 0 || target_edge_length == 0 ||
        target_vertex_count < -1 || target_face_count < -1 || target_edge_length < -1)
        throw std::invalid_argument("Invalid target sizing");
    std::vector<int> remap(static_cast<size_t>(v.shape(0)), -1);
    MatrixXf V(3,v.shape(0)), outV;
    MatrixXu F(3,f.shape(0)*(f.shape(1)==4 ? 2 : 1)), outF;
    int used=0, face=0;
    for (py::ssize_t i=0; i<f.shape(0); ++i) {
        uint32_t ids[4];
        for (py::ssize_t k=0; k<f.shape(1); ++k) {
            int old=f(i,k);
            if (remap[old]<0) {
                remap[old]=used;
                for (int d=0; d<3; ++d) V(d,used)=v(old,d);
                ++used;
            }
            ids[k]=static_cast<uint32_t>(remap[old]);
        }
        F.col(face++) << ids[0],ids[1],ids[2];
        if (f.shape(1)==4) F.col(face++) << ids[3],ids[0],ids[2];
    }
    V.conservativeResize(3,used);
    for (int i=0; i<F.cols(); ++i) {
        Eigen::Vector3f e1=V.col(F(1,i))-V.col(F(0,i)), e2=V.col(F(2,i))-V.col(F(0,i));
        float area=e1.cross(e2).squaredNorm();
        if (!std::isfinite(area) || !(area>0)) throw std::invalid_argument("Degenerate triangle");
    }
    batch_process("<memory>","<memory>",rosy,posy,target_edge_length,target_face_count,
        target_vertex_count,crease_angle,extrinsic,align_to_boundaries,smooth_iterations,
        knn_points,pure_quad,deterministic,&F,&V,&outF,&outV);
    if (outV.rows()!=3 || outV.cols()<=0 || outV.cols()>std::numeric_limits<int>::max() ||
        outF.cols()<=0 || (outF.rows()!=3 && outF.rows()!=4))
        throw std::runtime_error("Invalid remeshing output");
    py::array_t<float> result_v({static_cast<py::ssize_t>(outV.cols()),py::ssize_t(3)});
    py::array_t<int> result_f({static_cast<py::ssize_t>(outF.cols()),static_cast<py::ssize_t>(outF.rows())});
    auto vv=result_v.mutable_unchecked<2>(); auto ff=result_f.mutable_unchecked<2>();
    for (py::ssize_t i=0; i<vv.shape(0); ++i)
        for (int k=0; k<3; ++k) {
            float x=outV(k,i);
            if (!std::isfinite(x)) throw std::runtime_error("Nonfinite vertex");
            vv(i,k)=x;
        }
    for (py::ssize_t i=0; i<ff.shape(0); ++i)
        for (py::ssize_t k=0; k<ff.shape(1); ++k) {
            auto x=outF(k,i);
            if (x>=static_cast<uint32_t>(outV.cols())) throw std::runtime_error("Invalid face index");
            ff(i,k)=static_cast<int>(x);
        }
    return std::make_tuple(result_v,result_f);""" + source[j:]
    p.write_text(source, encoding="utf-8")

def patch_lkh(root):
    # Modern scikit-build-core rejects the old non-PEP-621 project.url key.
    replace(root / "pyproject.toml", 'url = "https://github.com/fikisipi/elkai"\n', "")
    p = root / "LKH-3.0.8/SRC/LKHmain.c"
    replace(p, "void ElkaiSolveProblem(gbString params, gbString problem, int *tourSize, int **tourPtr) {\n    ClearLines();",
        "void ElkaiSolveProblem(gbString params, gbString problem, int *tourSize, int **tourPtr) {\n"
        "    ReadableTourClear();\n    *tourSize = 0;\n    if (tourPtr) *tourPtr = NULL;\n    ClearLines();")
    p = root / "elkai/_elkai.c"
    replace(p, """    if(PyObject_Length(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "Expected two arguments");
        return 0;
    }

    PyObject *arg1 = PyObject_GetItem(args, PyLong_FromLong(0));
    PyObject *arg2 = PyObject_GetItem(args, PyLong_FromLong(1));

    if(!PyUnicode_Check(arg1) || !PyUnicode_Check(arg2)) {
        PyErr_SetString(PyExc_TypeError, "Arguments must be strings");
        return 0;
    }""",
        """    PyObject *arg1, *arg2;
    if (!PyArg_ParseTuple(args, "UU", &arg1, &arg2))
        return NULL;""")
    replace(p, "    gbString params = gb_make_string(paramsStr);",
        "    if (!paramsStr || !problemStr) return NULL;\n    gbString params = gb_make_string(paramsStr);")
    replace(p, "    int *tourPtr;", "    int *tourPtr = NULL;")
    replace(p, """        gb_free_string(problem);
        return 0;
    }

    ElkaiSolveProblem""",
        """        gb_free_string(problem);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "LKH solver failed");
        return NULL;
    }

    ElkaiSolveProblem""")
    replace(p, """    if(PyErr_Occurred() != 0) {
        return 0;
    }

    PyObject *list = PyList_New(tourSize);""",
        """    gb_free_string(params);
    gb_free_string(problem);
    if (PyErr_Occurred()) return NULL;
    if (tourSize <= 0 || !tourPtr) {
        PyErr_SetString(PyExc_RuntimeError, "LKH returned no tour");
        return NULL;
    }
    PyObject *list = PyList_New(tourSize);
    if (!list) return NULL;""")
    replace(p, """        PyList_SetItem(list, i, tourElement);
    }

    gb_free_string(params);
    gb_free_string(problem);

    return list;""",
        """        if (!tourElement) { Py_DECREF(list); return NULL; }
        PyList_SET_ITEM(list, i, tourElement);
    }
    return list;""")
    # Deprecated solver is not exposed by the sindre_bind adapter.
    # Its allocation/error paths require separate auditing before admission.

PATCHES = {"densecrf": patch_densecrf, "instant_meshes": patch_instant,
           "xatlas": patch_xatlas, "lkh": patch_lkh}

def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=[*SOURCES, "all"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path)
    parser.add_argument("--stage-lkh", action="store_true", help="Copy patched LKH into the native sindre_bind build tree")
    parser.add_argument("--stage-native", action="store_true", help="Prepare selected native backend under src/")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    for name in SOURCES if args.backend == "all" else [args.backend]:
        url, commit = SOURCES[name]
        root = workspace / name
        if root.exists():
            raise FileExistsError(f"Use a fresh workspace: {root}")
        run("git", "clone", "--no-checkout", url, str(root))
        run("git", "checkout", "--detach", commit, cwd=root)
        run("git", "submodule", "update", "--init", "--recursive", cwd=root)
        PATCHES[name](root)
        if (args.stage_lkh or args.stage_native) and name == "lkh":
            vendor = Path(__file__).resolve().parents[1] / "src/lkh/vendor"
            if vendor.exists():
                raise FileExistsError(f"Use a clean source tree: {vendor}")
            shutil.copytree(root / "LKH-3.0.8/SRC", vendor / "SRC")
            shutil.copy2(root / "LICENSE", vendor / "LICENSE")
            shutil.copy2(root / "elkai/_elkai.c", vendor / "binding.c")
            p = vendor / "binding.c"
            replace(p, '    "_elkai",', '    "_lkh",')
            replace(p, "PyInit__elkai(void)", "PyInit__lkh(void)")
            replace(p, '    {"_deprecated_solve", (PyCFunction) PyDeprecatedSolve, METH_VARARGS, "_deprecated_solve(matrix, runs): Solves an ATSP problem."},\n', "")
        if args.stage_native and name in ("densecrf", "instant_meshes"):
            vendor = Path(__file__).resolve().parents[1] / "src" / name / "vendor"
            if vendor.exists():
                raise FileExistsError(f"Use a clean source tree: {vendor}")
            if name == "densecrf":
                shutil.copytree(root / "pydensecrf/densecrf", vendor)
                shutil.copy2(root / "LICENSE", vendor / "LICENSE.binding")
                p = vendor / "src/densecrf.cpp"
                replace(p, '#include <cmath>', '#include <cmath>\n#include <memory>')
                replace(p, 'addPairwiseEnergy( new PairwisePotential( features, function, kernel_type, normalization_type ) );',
                    'std::unique_ptr<LabelCompatibility> guard(function);\n'
                    '\tstd::unique_ptr<PairwisePotential> potential(new PairwisePotential(features, guard.get(), kernel_type, normalization_type));\n'
                    '\tguard.release();\n\taddPairwiseEnergy(potential.release());')
                replace(p, 'pairwise_.push_back( potential );',
                    'std::unique_ptr<PairwisePotential> guard(potential);\n\tpairwise_.push_back(guard.get());\n\tguard.release();')
            else:
                # Preserve nested upstream dependencies, but exclude Git metadata.
                shutil.copytree(root, vendor, ignore=shutil.ignore_patterns(".git", ".github"))
                p = vendor / "src/bindings.cpp"
                replace(p, "PYBIND11_MODULE(_pyinstantmeshes, m)", "PYBIND11_MODULE(_instant_meshes, m)")
                patch_instant_memory(vendor)
                p = vendor / "CMakeLists.txt"
                replace(p, "set(CMAKE_CXX_STANDARD 11)", "set(CMAKE_CXX_STANDARD 17)")
                replace(p, "-std=gnu++11", "-std=gnu++17")
                replace(p, "-std=c++11", "-std=c++17")
                replace(p, "add_subdirectory(external/instant-meshes/ext/tbb EXCLUDE_FROM_ALL)",
                    "add_subdirectory(external/instant-meshes/ext/tbb EXCLUDE_FROM_ALL)\n"
                    "set_property(TARGET tbb_static PROPERTY CXX_STANDARD 11)\n"
                    "if(MSVC)\n  add_compile_definitions(_HAS_STD_BYTE=0)\n  target_compile_definitions(tbb_static PRIVATE _HAS_STD_BYTE=0)\nendif()")
                replace(p, "pybind11_add_module(_pyinstantmeshes", "pybind11_add_module(_instant_meshes")
                replace(p, "target_link_libraries(_pyinstantmeshes", "target_link_libraries(_instant_meshes")
                replace(p, "set_target_properties(_pyinstantmeshes", "set_target_properties(_instant_meshes")
                replace(p, "install(TARGETS _pyinstantmeshes DESTINATION pyinstantmeshes)", "install(TARGETS _instant_meshes DESTINATION sindre_bind)\ninstall(FILES LICENSE DESTINATION sindre_bind/licenses/instant_meshes)")
        if args.wheel_dir:
            wheel_dir = args.wheel_dir.resolve()
            wheel_dir.mkdir(parents=True, exist_ok=True)
            run(sys.executable, "-m", "pip", "wheel", "--no-deps",
                "--wheel-dir", str(wheel_dir), str(root))

if __name__ == "__main__":
    main()
