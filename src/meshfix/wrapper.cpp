#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <map>
#include <memory>
#include <numeric>
#include <limits>
#include <vector>
#include <string>
#include <filesystem>
#include <stdexcept>
#include "include/TMesh/tmesh.h"

namespace py = pybind11;
using namespace T_MESH;
using Vertices = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Faces = py::array_t<long long, py::array::c_style | py::array::forcecast>;
namespace fs = std::filesystem;

// Every exposed operation retains the GIL; TMesh uses process-global state.
static std::map<size_t, std::unique_ptr<Basic_TMesh>> meshes;
static size_t next_id = 0;
static void init_tmesh() {
    static const bool initialized = [] { TMesh::init(); return true; }();
    (void)initialized;
}
static Basic_TMesh& get_mesh(size_t id) {
    auto it = meshes.find(id);
    if (it == meshes.end()) throw py::value_error("Invalid or released mesh ID");
    return *it->second;
}
static std::vector<Vertex*> vertices_of(Basic_TMesh& mesh) {
    std::vector<Vertex*> result;
    Node* n; Vertex* v;
    FOREACHVVVERTEX((&mesh.V), v, n) result.push_back(v);
    return result;
}
static Faces validate_arrays(Vertices vertices, py::array raw_faces) {
    auto v = vertices.unchecked<2>();
    std::string kind = raw_faces.dtype().attr("kind").cast<std::string>();
    if (kind != "i" && kind != "u") throw py::value_error("Face indices must be integers");
    Faces faces = Faces::ensure(raw_faces);
    if (!faces) throw py::value_error("Face indices cannot be converted to int64");
    auto f = faces.unchecked<2>();
    if (v.shape(1) != 3 || f.shape(1) != 3 || v.shape(0) == 0 || f.shape(0) == 0)
        throw py::value_error("Vertices and faces must be nonempty arrays with shape (N, 3)");
    if (v.shape(0) > 1000000 || f.shape(0) > 3000000)
        throw py::value_error("Mesh exceeds supported size");
    for (py::ssize_t i = 0; i < v.shape(0); ++i)
        for (int j = 0; j < 3; ++j)
            if (!std::isfinite(v(i,j))) throw py::value_error("Vertex coordinates must be finite");
    for (py::ssize_t i = 0; i < f.shape(0); ++i) {
        for (int j = 0; j < 3; ++j)
            if (f(i,j) < 0 || f(i,j) >= v.shape(0)) throw py::value_error("Face index out of bounds");
        if (f(i,0) == f(i,1) || f(i,1) == f(i,2) || f(i,0) == f(i,2))
            throw py::value_error("A triangle requires three distinct vertex indices");
    }
    return faces;
}
static std::unique_ptr<Basic_TMesh> from_arrays(Vertices vertices, py::array raw_faces) {
    auto faces = validate_arrays(vertices, raw_faces);
    init_tmesh();
    auto v = vertices.unchecked<2>();
    auto f = faces.unchecked<2>();
    auto mesh = std::make_unique<Basic_TMesh>();
    std::vector<Vertex*> ptrs;
    ptrs.reserve(static_cast<size_t>(v.shape(0)));
    for (py::ssize_t i = 0; i < v.shape(0); ++i) {
        auto p = mesh->newVertex(v(i,0), v(i,1), v(i,2));
        mesh->V.appendTail(p); ptrs.push_back(p);
    }
    // Use an explicit edge table: adjacency is incomplete during construction,
    // so Vertex::getEdge cannot reliably find edges until all faces exist.
    std::map<std::pair<long long, long long>, Edge*> edge_table;
    auto edge = [&](long long a, long long b) {
        auto key = std::make_pair(std::min(a,b), std::max(a,b));
        auto it = edge_table.find(key);
        if (it != edge_table.end()) return it->second;
        auto e = mesh->newEdge(ptrs[a],ptrs[b]);
        mesh->E.appendTail(e);
        if (!ptrs[a]->e0) ptrs[a]->e0 = e;
        if (!ptrs[b]->e0) ptrs[b]->e0 = e;
        edge_table.emplace(key,e); return e;
    };
    for (py::ssize_t i = 0; i < f.shape(0); ++i) {
        auto e1 = edge(f(i,0),f(i,1));
        auto e2 = edge(f(i,1),f(i,2));
        auto e3 = edge(f(i,2),f(i,0));
        auto triangle = mesh->CreateTriangle(e1, e2, e3);
        if (!triangle) triangle = mesh->CreateUnorientedTriangle(e1, e2, e3);
        if (!triangle) throw py::value_error("Cannot create a manifold triangle from the supplied faces");
    }
    mesh->forceNormalConsistence();
    mesh->duplicateNonManifoldVertices();
    mesh->removeVertices(); // Remove unused vertices before topology algorithms.
    mesh->eulerUpdate();
    if (const char* error = mesh->checkConnectivity()) throw std::runtime_error(error);
    return mesh;
}
static py::tuple to_arrays(Basic_TMesh& mesh) {
    auto ptrs = vertices_of(mesh);
    py::array_t<double> vertices({static_cast<py::ssize_t>(ptrs.size()), py::ssize_t(3)});
    py::array_t<int> faces({static_cast<py::ssize_t>(mesh.T.numels()), py::ssize_t(3)});
    auto v = vertices.mutable_unchecked<2>(); auto f = faces.mutable_unchecked<2>();
    std::unordered_map<Vertex*, int> indices;
    indices.reserve(ptrs.size());
    for (size_t i = 0; i < ptrs.size(); ++i) {
        indices.emplace(ptrs[i], static_cast<int>(i));
        v(i,0) = ptrs[i]->x; v(i,1) = ptrs[i]->y; v(i,2) = ptrs[i]->z;
    }
    Node* n; Triangle* t; size_t i = 0;
    FOREACHVTTRIANGLE((&mesh.T), t, n) {
        if (!t->e1 || !t->e2 || !t->e3) throw std::runtime_error("Invalid triangle topology");
        f(i,0) = indices.at(t->v1()); f(i,1) = indices.at(t->v2()); f(i,2) = indices.at(t->v3()); ++i;
    }
    return py::make_tuple(vertices, faces);
}
static std::vector<size_t> component_ids(Basic_TMesh& mesh, const std::vector<Vertex*>& ptrs) {
    std::unordered_map<Vertex*, size_t> indices;
    indices.reserve(ptrs.size());
    std::vector<size_t> roots(ptrs.size()); std::iota(roots.begin(), roots.end(), 0);
    for (size_t i = 0; i < ptrs.size(); ++i) indices.emplace(ptrs[i], i);
    auto root = [&](size_t a) { while (roots[a] != a) { roots[a] = roots[roots[a]]; a = roots[a]; } return a; };
    Node* n; Triangle* t;
    FOREACHVTTRIANGLE((&mesh.T), t, n) {
        size_t a = root(indices.at(t->v1()));
        roots[root(indices.at(t->v2()))] = a;
        roots[root(indices.at(t->v3()))] = a;
    }
    for (size_t i = 0; i < roots.size(); ++i) roots[i] = root(i);
    return roots;
}
static py::tuple closest(Basic_TMesh& mesh) {
    auto ptrs = vertices_of(mesh); auto components = component_ids(mesh, ptrs);
    double distance = std::numeric_limits<double>::infinity();
    int a = -1, b = -1;
    std::vector<size_t> boundary;
    for (size_t i = 0; i < ptrs.size(); ++i)
        if (ptrs[i]->e0 && ptrs[i]->isOnBoundary()) boundary.push_back(i);
    if (boundary.empty() || std::all_of(boundary.begin(), boundary.end(), [&](size_t i) {
        return components[i] == components[boundary.front()];
    })) return py::make_tuple(false, a, b, distance);
    for (size_t k = 0; k < boundary.size(); ++k) {
        size_t i = boundary[k];
        for (size_t l = k+1; l < boundary.size(); ++l) {
            size_t j = boundary[l];
            if (components[i] == components[j]) continue;
            double d = std::hypot(std::hypot(double(ptrs[i]->x-ptrs[j]->x), double(ptrs[i]->y-ptrs[j]->y)), double(ptrs[i]->z-ptrs[j]->z));
            if (d < distance) { distance = d; a = static_cast<int>(i); b = static_cast<int>(j); }
        }
    }
    return py::make_tuple(a >= 0, a, b, distance);
}
static bool join(Basic_TMesh& mesh, int a, int b) {
    auto ptrs = vertices_of(mesh);
    if (a < 0 || b < 0 || a >= static_cast<int>(ptrs.size()) || b >= static_cast<int>(ptrs.size()))
        throw py::value_error("Vertex index out of bounds");
    if (a == b || !ptrs[a]->e0 || !ptrs[b]->e0 || !ptrs[a]->isOnBoundary() || !ptrs[b]->isOnBoundary()) return false;
    auto components = component_ids(mesh, ptrs);
    if (components[a] == components[b]) return false;
    // The library creates actual bridge triangles and updates adjacency/list ownership.
    bool joined = mesh.joinBoundaryLoops(ptrs[a], ptrs[b], true, false) != nullptr;
    if (joined) mesh.eulerUpdate();
    return joined;
}
static bool fill(Basic_TMesh& mesh) {
    if (mesh.T.numels() == 0 || mesh.boundaries() == 0) return false;
    return mesh.fillSmallBoundaries(0, false) > 0;
}
static void repair(Basic_TMesh& mesh, bool remove_small, bool fill_holes, bool clean,
                   bool join_components, double threshold) {
    if (!std::isfinite(threshold) || threshold < 0) throw py::value_error("Join distance must be finite and nonnegative");
    // Join while boundaries exist, before removal/filling makes joining impossible.
    if (join_components) {
        while (true) {
            auto pair = closest(mesh);
            if (!pair[0].cast<bool>() || pair[3].cast<double>() > threshold) break;
            if (!join(mesh, pair[1].cast<int>(), pair[2].cast<int>())) break;
        }
    }
    if (remove_small && mesh.T.numels()) mesh.removeSmallestComponents();
    if (fill_holes) fill(mesh);
    if (clean && mesh.T.numels() && !mesh.meshclean())
        throw std::runtime_error("Mesh cleaning could not resolve all intersections/degeneracies");
}
static fs::path path_for(const std::string& path, const std::string& ext, bool output) {
    if (path.empty() || path.find('\0') != std::string::npos) throw py::value_error("File path must be nonempty and contain no NUL");
    auto result = fs::u8path(path);
    if (output && result.extension().empty()) {
        if (ext.empty()) throw py::value_error("Output requires a supported extension or explicit format");
        result += ext[0] == '.' ? ext : "." + ext;
    }
    if (output) {
        std::string suffix = result.extension().string();
        for (auto& c : suffix) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (suffix != ".stl" && suffix != ".obj" && suffix != ".ply" && suffix != ".off" && suffix != ".wrl" && suffix != ".iv" && suffix != ".eff")
            throw py::value_error("Unsupported output mesh format");
    }
    return result;
}
static void save(Basic_TMesh& mesh, const fs::path& path) {
    if (mesh.save(path.string().c_str()) != 0) throw std::runtime_error("Could not save mesh file");
}
PYBIND11_MODULE(meshfix, m) {
    py::register_local_exception_translator([](std::exception_ptr p) {
        try { if (p) std::rethrow_exception(p); }
        catch (const char* message) { PyErr_SetString(PyExc_RuntimeError, message); }
    });
    m.def("mesh_from_numpy", [](Vertices v, py::array f) {
        auto mesh = from_arrays(v,f); size_t id = next_id++;
        meshes.emplace(id, std::move(mesh)); return id;
    }, py::arg("vertices"), py::arg("faces"));
    m.def("mesh_to_numpy", [](size_t id) { return to_arrays(get_mesh(id)); });
    m.def("release_mesh", [](size_t id) { meshes.erase(id); });
    m.def("remove_small_components", [](size_t id) { return get_mesh(id).removeSmallestComponents(); });
    m.def("fill_holes", [](size_t id) { return fill(get_mesh(id)); });
    m.def("clean_mesh", [](size_t id) { return get_mesh(id).meshclean(); });
    m.def("flip_normals", [](size_t id) { get_mesh(id).flipNormals(); });
    m.def("find_closest_between_components", [](size_t id) { return closest(get_mesh(id)); });
    m.def("join_vertices", [](size_t id, int a, int b) { return join(get_mesh(id),a,b); });
    m.def("mesh_fix", [](Vertices v, py::array f, bool remove, bool holes, bool clean, bool connect, double threshold) -> py::tuple {
        if (!std::isfinite(threshold) || threshold < 0) throw py::value_error("Join distance must be finite and nonnegative");
        if (!remove && !holes && !clean && !connect) {
            auto faces = validate_arrays(v,f);
            return py::make_tuple(v.attr("copy")(), faces.attr("astype")("int32"));
        }
        auto mesh = from_arrays(v,f); repair(*mesh,remove,holes,clean,connect,threshold); return to_arrays(*mesh);
    }, py::arg("vertices"), py::arg("faces"), py::arg("remove_small")=true, py::arg("fill_holes")=true,
       py::arg("clean_mesh")=true, py::arg("join_components")=false, py::arg("join_distance_threshold")=0.5);
    m.def("load_mesh", [](const std::string& path, const std::string& ext) {
        init_tmesh(); Basic_TMesh mesh; auto source = path_for(path,ext,false);
        if (mesh.load(source.string().c_str()) != 0) throw std::runtime_error("Could not load mesh file");
        return to_arrays(mesh);
    }, py::arg("file_path"), py::arg("ext")="stl");
    m.def("save_mesh", [](Vertices v, py::array f, const std::string& path, const std::string& ext) {
        auto output = path_for(path,ext,true); auto mesh = from_arrays(v,f); save(*mesh,output); return "网格保存成功";
    }, py::arg("vertices"), py::arg("faces"), py::arg("file_path"), py::arg("ext")="stl");
    m.def("file_fix", [](const std::string& input, const std::string& output, const std::string& ext) {
        init_tmesh(); Basic_TMesh mesh; auto source = path_for(input,ext,false); auto target = path_for(output,ext,true);
        if (mesh.load(source.string().c_str()) != 0) throw std::runtime_error("Could not load mesh file");
        repair(mesh,true,true,true,false,0.5); save(mesh,target); return "网格修复成功";
    }, py::arg("input_file"), py::arg("output_file"), py::arg("file_format")="");
}
