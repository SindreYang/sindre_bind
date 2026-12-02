"""准备固定上游源码并应用最小安全补丁。"""
import argparse
import re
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
    """精确匹配一次并替换源码，避免补丁静默失效。

    Args:
        path: 目标文件。
        old: 唯一匹配的原文。
        new: 替换文本。
    """
    data = path.read_text(encoding="utf-8")
    if data.count(old) != 1:
        raise RuntimeError(f"Patch anchor does not match exactly once: {path}: {old[:80]!r}")
    path.write_text(data.replace(old, new, 1), encoding="utf-8")

def patch_densecrf(root):
    """修复 DenseCRF 源码构建与数值边界。

    Args:
        root: 上游源码目录。
    """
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
    """修复 xatlas 上游绑定的数组和资源检查。

    Args:
        root: 上游源码目录。
    """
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
    """修复 Instant Meshes 原始包装层输入及文件操作。

    Args:
        root: 上游源码目录。
    """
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
    """将批处理输入输出改为内存矩阵，保留原始算法。

    Args:
        vendor: 待修改的源码目录。
    """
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
    replace(p, "#include <locale>", "#include <locale>\n#include <vector>\n#include <mutex>")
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
    // 输入已复制至本地矩阵。纯原生计算释放 GIL，但保护上游进程级状态。
    // 先释放 GIL 再加锁；离开作用域时先解锁，再重新获取 GIL，避免锁顺序反转。
    {
        static std::mutex batch_mutex;
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> guard(batch_mutex);
        batch_process("<memory>","<memory>",rosy,posy,target_edge_length,target_face_count,
            target_vertex_count,crease_angle,extrinsic,align_to_boundaries,smooth_iterations,
            knn_points,pure_quad,deterministic,&F,&V,&outF,&outV);
    }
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
    # Do not expose the old file wrapper in the integrated module.
    i = source.index('    m.def("remesh_file",')
    source = source[:i] + "}\n"
    # 保留签名及默认值，只替换原生运行时文档。
    source = source.replace("Python bindings for Instant Meshes - fast automatic retopology", "Instant Meshes 内存重网格原生模块。")
    begin = source.index('R"pbdoc(', source.index('m.def("remesh",'))
    end = source.index(')pbdoc"', begin) + len(')pbdoc"')
    source = source[:begin] + 'R"pbdoc(\n        基于原始 Instant Meshes 算法重建网格。\n\n        Args:\n            vertices: (N, 3) 有限顶点坐标。\n            faces: 零基三角面或四边形索引。\n            target_vertex_count: 目标顶点数，-1 表示自动。\n            target_face_count: 目标面数，-1 表示自动。\n            target_edge_length: 目标边长，-1 表示自动。\n            rosy: 方向场对称类型，4 或 6。\n            posy: 位置场对称类型，3 或 4。\n            crease_angle: 折痕角度阈值，单位为度，-1 表示禁用。\n            extrinsic: 是否使用外在模式。\n            align_to_boundaries: 是否对齐边界。\n            smooth_iterations: 非负平滑次数。\n            knn_points: 正整数近邻数量。\n            pure_quad: 是否要求纯四边形。\n            deterministic: 是否启用确定性模式。\n\n        Returns:\n            独立的顶点及面索引数组。\n\n        Raises:\n            ValueError: 输入或目标参数非法。\n            RuntimeError: 原生计算失败或输出无效。\n    )pbdoc"' + source[end:]
    p.write_text(source, encoding="utf-8")

def patch_instant_cxx20(vendor, scratch):
    """迁移旧调度接口至 C++20 兼容的 oneTBB。

    Args:
        vendor: 待修改的源码目录。
        scratch: 独立依赖检出目录。
    """
    root = vendor / "external/instant-meshes"
    tbb = vendor / "external/oneTBB"
    # Export the pinned commit without copying Git's read-only pack files.
    # Clone outside the staged tree; keep its metadata in the scratch workspace.
    tbb_checkout = scratch / "oneTBB-source"
    if tbb_checkout.exists():
        raise FileExistsError(f"Use a fresh scratch checkout: {tbb_checkout}")
    run("git", "clone", "--no-checkout", "https://github.com/uxlfoundation/oneTBB.git", str(tbb_checkout))
    run("git", "checkout", "--detach", "41158a44ab3fb7ac5df7f99ef82626c87607447f", cwd=tbb_checkout)
    shutil.copytree(tbb_checkout, tbb, ignore=shutil.ignore_patterns(".git"))
    # Avoid stale duplicate legacy TBB headers in the native include path.
    shutil.rmtree(root / "ext/tbb")
    # Eigen 3.4 is C++20-compatible without restoring removed std::binders.
    eigen_checkout = scratch / "eigen-source"
    eigen = vendor / "external/eigen"
    run("git", "clone", "--no-checkout", "https://github.com/eigen-mirror/eigen.git", str(eigen_checkout))
    run("git", "checkout", "--detach", "3147391d946bb4b6c68edd901f2add6ac1f31f8c", cwd=eigen_checkout)
    shutil.copytree(eigen_checkout / "Eigen", eigen / "Eigen")
    shutil.copytree(eigen_checkout / "unsupported", eigen / "unsupported")
    for license_file in eigen_checkout.glob("COPYING.*"):
        shutil.copy2(license_file, eigen / license_file.name)
    # No GUI code is compiled and the old NanoGUI Eigen is not on the include path.
    shutil.rmtree(root / "ext/nanogui/ext/eigen")
    p = root / "src/common.h"
    replace(p, "#include <tbb/tbb.h>",
        "#include <tbb/tbb.h>\n#include <tbb/global_control.h>\n#include <tbb/parallel_invoke.h>\n#include <memory>\n#include <exception>")
    # Use the standard C++20 constant instead of platform-dependent M_PI.
    replace(root / "src/common.h", "#include <Eigen/Core>",
        "#include <numbers>\n#include <Eigen/Core>")
    for filename in ("common.h", "normal.cpp", "adjacency.cpp", "extract.cpp",
                     "hierarchy.cpp", "bvh.cpp", "field.cpp"):
        p = root / "src" / filename
        data = p.read_text(encoding="utf-8")
        updated, count = re.subn(r"\bM_PI\b", "std::numbers::pi", data)
        if not count:
            raise RuntimeError(f"Expected legacy pi constant in {p}")
        p.write_text(updated, encoding="utf-8")
    p = root / "src/field.cpp"
    replace(p, "    tbb::task_scheduler_init init(nprocs);",
        "    std::unique_ptr<tbb::global_control> limit;\n"
        "    if (nprocs > 0) limit = std::make_unique<tbb::global_control>(tbb::global_control::max_allowed_parallelism, static_cast<size_t>(nprocs));")
    p = root / "src/bvh.cpp"
    replace(p, "struct BVHBuildTask : public tbb::task {", "struct BVHBuildTask {")
    replace(p, "    task *execute() {", "    void execute() {")
    data = p.read_text(encoding="utf-8")
    start = data.index("    void execute() {")
    end = data.index("    static void execute_serially(", start)
    body = data[start:end].replace("return nullptr;", "return;")
    i = body.index("        /* Create an empty parent task */")
    j = body.index("        return this;", i) + len("        return this;")
    body = body[:i] + """        // Same disjoint child ranges, joined before this frame returns.
        tbb::parallel_invoke(
            [&] { BVHBuildTask(bvh, node_idx_left, start, start+left_count, temp).execute(); },
            [&] { BVHBuildTask(bvh, node_idx_right, start+left_count, end, temp+left_count).execute(); });""" + body[j:]
    p.write_text(data[:start] + body + data[end:], encoding="utf-8")
    replace(p, """    uint32_t *temp = new uint32_t[total_size];
    BVHBuildTask& task = *new(tbb::task::allocate_root())
        BVHBuildTask(*this, 0u, mIndices, mIndices + total_size, temp);
    tbb::task::spawn_root_and_wait(task);
    delete[] temp;""",
        """    std::vector<uint32_t> temp(total_size);
    BVHBuildTask(*this, 0u, mIndices, mIndices + total_size, temp.data()).execute();""")
    replace(p, "tbb::parallel_deterministic_reduce(range, 0, map, reduce)",
        "tbb::parallel_deterministic_reduce(range, 0.0, map, reduce)")
    # The original traversal asserted only AFTER writing into its fixed stack.
    # Check before every push in release AND debug; a full stack is valid.
    p = root / "src/bvh.cpp"
    data = p.read_text(encoding="utf-8")
    old = "    uint32_t stack_idx = 0;"
    if data.count(old) != 6:
        raise RuntimeError("Unexpected BVH traversal count")
    # Replace original assignments before adding the helper (avoid recursion).
    data, count = re.subn(r"stack\[stack_idx\+\+\] = ([^;]+);", r"push_node(\1);", data)
    if count != 11:
        raise RuntimeError(f"Unexpected BVH push count: {count}")
    data = data.replace(old, old + """
    auto push_node = [&](uint32_t child) {
        if (stack_idx >= 64)
            throw std::runtime_error("BVH traversal depth exceeds fixed stack");
        stack[stack_idx++] = child;
    };""")
    data, count = re.subn(r"(?m)^[ \t]*assert\(stack_idx<64\);\n", "", data)
    if count != 8:
        raise RuntimeError(f"Unexpected BVH assertion count: {count}")
    p.write_text(data, encoding="utf-8")
    # Batch-created hierarchies own adjacency arrays but previously did not free
    # them on destruction (the GUI calls free() explicitly). free() is idempotent.
    p = root / "src/hierarchy.h"
    replace(p, "    MultiResolutionHierarchy();",
        "    MultiResolutionHierarchy();\n    ~MultiResolutionHierarchy() { free(); }\n    MultiResolutionHierarchy(const MultiResolutionHierarchy &) = delete;\n    MultiResolutionHierarchy &operator=(const MultiResolutionHierarchy &) = delete;")
    # Worker exceptions must be propagated to Python, never std::terminate.
    p = root / "src/field.h"
    replace(p, "    Optimizer(MultiResolutionHierarchy &mRes, bool interactive);",
        "    Optimizer(MultiResolutionHierarchy &mRes, bool interactive);\n    ~Optimizer() { shutdown(); }")
    replace(p, "    void shutdown() { mRunning = false; notify(); mThread.join(); }",
        """    void shutdown() {
        {
            std::lock_guard<ordered_lock> lock(mRes.mutex());
            mRunning = false;
            notify();
        }
        if (mThread.joinable()) mThread.join();
    }""")
    replace(p, "    std::thread mThread;", "    std::thread mThread;\n    std::exception_ptr mFailure;")
    p = root / "src/field.cpp"
    replace(p, "    mThread = std::thread(&Optimizer::run, this);",
        """    mThread = std::thread([this] {
        try { run(); }
        catch (...) {
            std::lock_guard<ordered_lock> lock(this->mRes.mutex());
            mFailure = std::current_exception();
            mRunning = false;
            mOptimizePositions = mOptimizeOrientations = false;
            notify();
        }
    });""")
    replace(p, "    while (mRunning && (mOptimizePositions || mOptimizeOrientations))\n        mCond.wait(mRes.mutex());",
        "    while (mRunning && (mOptimizePositions || mOptimizeOrientations))\n        mCond.wait(mRes.mutex());\n    if (mFailure) std::rethrow_exception(mFailure);")
    # Batch callers previously changed worker state outside its mutex.
    p = root / "src/batch.cpp"
    replace(p, """    optimizer.setRoSy(rosy);
    optimizer.setPoSy(posy);
    optimizer.setExtrinsic(extrinsic);""",
        """    {
        std::lock_guard<ordered_lock> lock(mRes.mutex());
        optimizer.setRoSy(rosy);
        optimizer.setPoSy(posy);
        optimizer.setExtrinsic(extrinsic);
    }""")
    for mode in ("Orientations", "Positions"):
        replace(p, f"    optimizer.optimize{mode}(-1);\n    optimizer.notify();",
            "    {\n        std::lock_guard<ordered_lock> lock(mRes.mutex());\n"
            f"        optimizer.optimize{mode}(-1);\n        optimizer.notify();\n    }}")
    # The pinned PSS dependency also uses the removed tbb::task API.
    # Its own fallback is std::stable_sort: preserve equal-key order in
    # deterministic mode, and retain upstream tbb::parallel_sort otherwise.
    for filename in ("hierarchy.cpp", "extract.cpp"):
        p = root / "src" / filename
        replace(p, "#include <parallel_stable_sort.h>", "#include <algorithm>")
        data = p.read_text(encoding="utf-8")
        if data.count("pss::parallel_stable_sort(") != 1:
            raise RuntimeError(f"Unexpected PSS call count: {p}")
        p.write_text(data.replace("pss::parallel_stable_sort(", "std::stable_sort("), encoding="utf-8")
    p = root / "src/meshio.cpp"
    replace(p, "struct obj_vertexHash : std::unary_function<obj_vertex, size_t> {",
        "struct obj_vertexHash {")
    # No deprecated -std flags, static CRT overrides or permissive compiler mode.
    p = vendor / "CMakeLists.txt"
    data = p.read_text(encoding="utf-8")
    i = data.index("# Instant meshes source files")
    data = data[i:]
    data = data.replace("_pyinstantmeshes", "_instant_meshes")
    data = data.replace("PRIVATE tbb_static", "PRIVATE TBB::tbb")
    data = data.replace("DESTINATION pyinstantmeshes", "DESTINATION sindre_bind/geometry")
    prefix = """# Imported core, native C++20, modern oneTBB.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(TBB_TEST OFF CACHE BOOL "" FORCE)
set(TCM_BUILD OFF CACHE BOOL "" FORCE)
set(TBB_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TBB_STRICT OFF CACHE BOOL "" FORCE)
set(TBBMALLOC_BUILD OFF CACHE BOOL "" FORCE)
set(TBBMALLOC_PROXY_BUILD OFF CACHE BOOL "" FORCE)
set(TBB_INSTALL OFF CACHE BOOL "" FORCE)
set(TBB_ENABLE_IPO OFF CACHE BOOL "" FORCE)
set(TBB_DISABLE_HWLOC_AUTOMATIC_SEARCH ON CACHE BOOL "" FORCE)
# Officially supported dynamic runtime, bundled alongside the extension.
set(BUILD_SHARED_LIBS ON)
add_subdirectory(external/oneTBB EXCLUDE_FROM_ALL)
if(WIN32)
  # Avoid binding to another package's tbb12.dll in the same Python process.
  set_target_properties(tbb PROPERTIES OUTPUT_NAME sindre_tbb_2023_2_0)
endif()
include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/external/instant-meshes/src
  ${CMAKE_CURRENT_SOURCE_DIR}/external/eigen
  ${CMAKE_CURRENT_SOURCE_DIR}/external/instant-meshes/ext/dset
  ${CMAKE_CURRENT_SOURCE_DIR}/external/instant-meshes/ext/pss
  ${CMAKE_CURRENT_SOURCE_DIR}/external/instant-meshes/ext/pcg32
  ${CMAKE_CURRENT_SOURCE_DIR}/external/instant-meshes/ext/rply
  ${CMAKE_CURRENT_SOURCE_DIR}/external/instant-meshes/ext/half
)
"""
    # The source tree's native build is the only place the upgraded TBB is used;
    # the separately built original wrapper is retained as a comparison baseline.
    p.write_text(prefix + data + """
target_compile_features(_instant_meshes PRIVATE cxx_std_20)
if(MSVC)
  # CMake already links TBB::tbb; suppress upstream hard-coded tbb12.lib pragma.
  target_compile_definitions(_instant_meshes PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX __TBB_NO_IMPLICIT_LINKAGE=1)
endif()
install(FILES LICENSE DESTINATION sindre_bind/licenses/instant_meshes)
install(FILES external/oneTBB/LICENSE.txt DESTINATION sindre_bind/licenses/oneTBB)
file(GLOB EIGEN_LICENSES "${CMAKE_CURRENT_SOURCE_DIR}/external/eigen/COPYING.*")
install(FILES ${EIGEN_LICENSES} DESTINATION sindre_bind/licenses/eigen)
if(WIN32)
  install(FILES "$<TARGET_FILE:tbb>" DESTINATION sindre_bind/geometry)
else()
  set_target_properties(_instant_meshes PROPERTIES INSTALL_RPATH "$ORIGIN")
  install(FILES "$<TARGET_FILE:tbb>" DESTINATION sindre_bind/geometry RENAME "$<TARGET_SONAME_FILE_NAME:tbb>")
endif()
""", encoding="utf-8")

def patch_lkh(root):
    """修复 LKH 构建、整数溢出及错误传播。

    Args:
        root: 上游源码目录。
    """
    # Modern scikit-build-core rejects the old non-PEP-621 project.url key.
    replace(root / "pyproject.toml", 'url = "https://github.com/fikisipi/elkai"\n', "")
    # Alpha values may subtract INT_MIN (the upstream Beta sentinel).
    # Widen before subtracting; only store representable candidate Alpha.
    p = root / "LKH-3.0.8/SRC/GenerateCandidates.c"
    replace(p, "    int a, d, Count;", "    GainType a;\n    int d, Count;")
    replace(p, "0 : d - From->NextCost;", "0 : (GainType) d - From->NextCost;")
    replace(p, "0 : d - To->NextCost;", "0 : (GainType) d - To->NextCost;")
    replace(p, "a = d - To->Beta;", "a = (GainType) d - To->Beta;")
    # INT_MIN is reserved for mandatory edges. Clamp only the stored value.
    replace(p, "            if (a <= MaxAlpha && IsPossibleCandidate(From, To)) {",
        """            if (a <= MaxAlpha && IsPossibleCandidate(From, To)) {
                if (!FixedOrCommon(From, To) && a <= INT_MIN)
                    a = (GainType) INT_MIN + 1;""")
    replace(p, """                while (--NN >= From->CandidateSet) {
                    if (a > NN->Alpha || (a == NN->Alpha && d >= NN->Cost))
                        break;
                    *(NN + 1) = *NN;
                }
                NN++;""",
        """                while (NN > From->CandidateSet) {
                    Candidate *prev = NN - 1;
                    if (a > prev->Alpha || (a == prev->Alpha && d >= prev->Cost))
                        break;
                    *NN = *prev;
                    --NN;
                }""")
    replace(p, "NN->Alpha = a;", "NN->Alpha = (int) a;")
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
    """执行外部命令，失败立即抛出异常。

    Args:
        args: 命令及参数。
        cwd: 可选工作目录。
    """
    subprocess.run(args, cwd=cwd, check=True)

def main():
    """解析参数、准备固定源码并按请求构建或暂存。"""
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
            vendor = Path(__file__).resolve().parents[1] / "src/optimization/lkh/vendor"
            if vendor.exists():
                raise FileExistsError(f"Use a clean source tree: {vendor}")
            shutil.copytree(root / "LKH-3.0.8/SRC", vendor / "SRC")
            shutil.copy2(root / "LICENSE", vendor / "LICENSE")
            shutil.copy2(root / "elkai/_elkai.c", vendor / "binding.c")
            p = vendor / "binding.c"
            replace(p, '    "_elkai",', '    "_lkh",')
            replace(p, "PyInit__elkai(void)", "PyInit__lkh(void)")
            # CPython 原生接口使用 UTF-8 文档，保留上游求解器的调用行为。
            replace(p, "solve_problem(params: str, problem: str): Solve a LKH problem.",
                "求解内部 LKH 问题。\\n\\nArgs:\\n    params: 求解参数文本。\\n    problem: TSPLIB 问题文本。\\n\\nReturns:\\n    一基节点路径列表。")
            replace(p, '    "_lkh",\n    "",', '    "_lkh",\n    "LKH 旅行商求解原生模块。",')
            replace(p, '    {"_deprecated_solve", (PyCFunction) PyDeprecatedSolve, METH_VARARGS, "_deprecated_solve(matrix, runs): Solves an ATSP problem."},\n', "")
        if args.stage_native and name in ("densecrf", "instant_meshes"):
            vendor = Path(__file__).resolve().parents[1] / "src" / ("geometry" if name == "instant_meshes" else "optimization") / name / "vendor"
            if vendor.exists():
                raise FileExistsError(f"Use a clean source tree: {vendor}")
            if name == "densecrf":
                shutil.copytree(root / "pydensecrf/densecrf", vendor)
                shutil.copy2(root / "LICENSE", vendor / "LICENSE.binding")
                p = vendor / "src/optimization/densecrf.cpp"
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
                patch_instant_cxx20(vendor, workspace)
        if args.wheel_dir:
            wheel_dir = args.wheel_dir.resolve()
            wheel_dir.mkdir(parents=True, exist_ok=True)
            run(sys.executable, "-m", "pip", "wheel", "--no-deps",
                "--wheel-dir", str(wheel_dir), str(root))

if __name__ == "__main__":
    main()
