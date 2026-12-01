#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <array>
#include <algorithm>
#include <unordered_map>
#include <map>
#include <memory>
#include <numeric>
#include <limits>
#include <vector>
#include <string>
#include <stdexcept>
#include "include/TMesh/tmesh.h"

namespace py = pybind11;
using namespace T_MESH;
using Vertices = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Faces = py::array_t<long long, py::array::c_style | py::array::forcecast>;
// Retain the GIL: the underlying TMesh kernel has process-global state.
static void init_tmesh() {
    static const bool initialized = [] { TMesh::init(); return true; }();
    (void)initialized;
}
static std::vector<Vertex*> vertices_of(Basic_TMesh& mesh) {
    std::vector<Vertex*> result;
    Node* n; Vertex* v;
    FOREACHVVVERTEX((&mesh.V), v, n) result.push_back(v);
    return result;
}
static Faces validate_arrays(Vertices vertices, py::array raw_faces) {
    if (vertices.ndim() != 2 || raw_faces.ndim() != 2)
        throw py::value_error("Vertices and faces must be two-dimensional arrays");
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
    bool nonmanifold = false;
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
        if (it != edge_table.end() && !(it->second->t1 && it->second->t2)) return it->second;
        auto e = mesh->newEdge(ptrs[a],ptrs[b]);
        mesh->E.appendTail(e);
        if (!ptrs[a]->e0) ptrs[a]->e0 = e;
        if (!ptrs[b]->e0) ptrs[b]->e0 = e;
        if (it != edge_table.end()) {
            // Mirror TMesh's indexed loader: cut overloaded edges and normalize
            // to a representable manifold before running topology algorithms.
            MARK_BIT(it->second, 5); MARK_BIT(e, 5); nonmanifold = true;
            it->second = e;
        } else edge_table.emplace(key,e);
        return e;
    };
    for (py::ssize_t i = 0; i < f.shape(0); ++i) {
        auto e1 = edge(f(i,0),f(i,1));
        auto e2 = edge(f(i,1),f(i,2));
        auto e3 = edge(f(i,2),f(i,0));
        auto triangle = mesh->CreateTriangle(e1, e2, e3);
        if (!triangle) triangle = mesh->CreateUnorientedTriangle(e1, e2, e3);
        if (!triangle) throw py::value_error("Cannot create a manifold triangle from the supplied faces");
    }
    mesh->removeVertices(); // TMesh topology algorithms require incident edges.
    if (nonmanifold) mesh->cutAndStitch();
    else {
        mesh->forceNormalConsistence();
        mesh->duplicateNonManifoldVertices();
    }
    mesh->deselectTriangles();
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
// Exact component-aware KD-tree. Homogeneous subtrees are skipped entirely.
struct BoundaryPoint {
    Vertex* vertex;
    size_t component;
    std::array<double, 3> xyz;
    size_t homogeneous;
};
constexpr size_t mixed = std::numeric_limits<size_t>::max();

static size_t build_tree(std::vector<BoundaryPoint>& points, size_t lo, size_t hi, int depth) {
    if (lo == hi) return mixed;
    const size_t mid = lo + (hi - lo) / 2;
    const int axis = depth % 3;
    std::nth_element(points.begin() + lo, points.begin() + mid, points.begin() + hi,
        [axis](const BoundaryPoint& a, const BoundaryPoint& b) { return a.xyz[axis] < b.xyz[axis]; });
    const size_t left = build_tree(points, lo, mid, depth + 1);
    const size_t right = build_tree(points, mid + 1, hi, depth + 1);
    auto& p = points[mid];
    p.homogeneous = (lo == mid || left == p.component) &&
                    (mid + 1 == hi || right == p.component) ? p.component : mixed;
    return p.homogeneous;
}

struct ClosestPair {
    Vertex* a = nullptr;
    Vertex* b = nullptr;
    double distance;
};

static void search_tree(const std::vector<BoundaryPoint>& points, size_t lo, size_t hi, int depth,
                        const BoundaryPoint& query, ClosestPair& best) {
    if (lo == hi) return;
    const size_t mid = lo + (hi - lo) / 2;
    const auto& p = points[mid];
    if (p.homogeneous == query.component) return;
    const int axis = depth % 3;
    const double delta = query.xyz[axis] - p.xyz[axis];
    if (p.component != query.component) {
        const double d = std::hypot(query.xyz[0]-p.xyz[0], query.xyz[1]-p.xyz[1], query.xyz[2]-p.xyz[2]);
        if (d <= best.distance && (!best.a || d < best.distance))
            best = {query.vertex, p.vertex, d};
    }
    if (delta < 0) {
        search_tree(points, lo, mid, depth + 1, query, best);
        if (-delta <= best.distance) search_tree(points, mid + 1, hi, depth + 1, query, best);
    } else {
        search_tree(points, mid + 1, hi, depth + 1, query, best);
        if (delta <= best.distance) search_tree(points, lo, mid, depth + 1, query, best);
    }
}

static ClosestPair closest(Basic_TMesh& mesh, double threshold) {
    ClosestPair best{nullptr, nullptr, threshold};
    if (mesh.T.numels() == 0 || mesh.shells() < 2) return best;
    auto ptrs = vertices_of(mesh);
    auto components = component_ids(mesh, ptrs);
    std::vector<BoundaryPoint> points;
    for (size_t i = 0; i < ptrs.size(); ++i) {
        auto* v = ptrs[i];
        if (v->e0 && v->isOnBoundary())
            points.push_back({v, components[i], {double(v->x), double(v->y), double(v->z)}, mixed});
    }
    if (points.empty() || build_tree(points, 0, points.size(), 0) != mixed) return best;
    for (const auto& p : points) {
        search_tree(points, 0, points.size(), 0, p, best);
        if (best.a && best.distance == 0) break;
    }
    return best;
}

static void validate_threshold(double threshold) {
    if (!std::isfinite(threshold) || threshold < 0)
        throw py::value_error("Join distance must be finite and nonnegative");
}

static int join_components(Basic_TMesh& mesh, double threshold) {
    validate_threshold(threshold);
    if (!mesh.T.numels()) return 0;
    int joined = 0;
    int remaining = mesh.shells();
    while (remaining > 1) {
        const auto pair = closest(mesh, threshold);
        if (!pair.a || !mesh.joinBoundaryLoops(pair.a, pair.b, true, false)) break;
        mesh.eulerUpdate();
        ++joined;
        const int now = mesh.shells();
        if (now >= remaining) break; // Native join must make progress.
        remaining = now;
    }
    return joined;
}

static bool fill(Basic_TMesh& mesh, int max_edges) {
    if (max_edges < 0) throw py::value_error("max_edges must be nonnegative");
    if (!mesh.T.numels() || !mesh.boundaries()) return false;
    const int before = mesh.T.numels();
    mesh.deselectTriangles(); // Never inherit native selection from another operation.
    mesh.fillSmallBoundaries(max_edges, false);
    mesh.deselectTriangles();
    mesh.eulerUpdate();
    return mesh.T.numels() > before; // The native return counts attempted holes.
}

static py::tuple copy_arrays(Vertices vertices, py::array raw_faces) {
    auto faces = validate_arrays(vertices, raw_faces);
    return py::make_tuple(vertices.attr("copy")(), faces.attr("astype")("int32"));
}

// One owner per mesh. No global IDs, manual release or duplicate file APIs.
class MeshFix {
    py::tuple input_;
    std::unique_ptr<Basic_TMesh> mesh_;

    Basic_TMesh& native() {
        if (!mesh_) {
            mesh_ = from_arrays(input_[0].cast<Vertices>(), input_[1].cast<py::array>());
            input_ = py::tuple();
        }
        return *mesh_;
    }

public:
    MeshFix(Vertices vertices, py::array faces) : input_(copy_arrays(vertices, faces)) {}

    py::tuple arrays() {
        if (mesh_) return to_arrays(*mesh_);
        return py::make_tuple(input_[0].attr("copy")(), input_[1].attr("copy")());
    }

    bool fill_holes(int max_edges) {
        if (max_edges < 0) throw py::value_error("max_edges must be nonnegative");
        return fill(native(), max_edges);
    }

    int remove_small_components(py::object min_area) {
        if (!min_area.is_none()) {
            const double area = min_area.cast<double>();
            if (!std::isfinite(area) || area < 0)
                throw py::value_error("min_area must be finite and nonnegative");
            if (area == 0) return 0;
            auto& mesh = native();
            return mesh.T.numels() ? mesh.removeSmallestComponents(area) : 0;
        }
        auto& mesh = native();
        return mesh.T.numels() ? mesh.removeSmallestComponents() : 0;
    }

    int join(double max_distance) {
        validate_threshold(max_distance);
        return join_components(native(), max_distance);
    }

    bool clean() {
        auto& mesh = native();
        return !mesh.T.numels() || mesh.meshclean();
    }

    void repair(bool remove, bool holes, bool cleanup, bool connect, double threshold) {
        validate_threshold(threshold);
        if (!remove && !holes && !cleanup && !connect) return;
        if (connect) join(threshold);
        if (remove) remove_small_components(py::none());
        if (holes) fill_holes(0);
        if (cleanup && !clean())
            throw std::runtime_error("Mesh cleaning could not resolve all intersections/degeneracies");
    }
};

PYBIND11_MODULE(meshfix, m) {
    py::register_local_exception_translator([](std::exception_ptr p) {
        try { if (p) std::rethrow_exception(p); }
        catch (const char* message) { PyErr_SetString(PyExc_RuntimeError, message); }
    });
    py::class_<MeshFix>(m, "MeshFix")
        .def(py::init<Vertices, py::array>(), py::arg("vertices"), py::arg("faces"))
        .def("to_numpy", &MeshFix::arrays, "Return independent vertex and face arrays.")
        .def("fill_holes", &MeshFix::fill_holes, py::arg("max_edges")=0,
             "Fill holes with at most max_edges boundary edges (0: all). Return whether faces were added.")
        .def("remove_small_components", &MeshFix::remove_small_components, py::arg("min_area")=py::none(),
             "Remove components below min_area; None keeps only the largest by face count.")
        .def("join_components", &MeshFix::join, py::arg("max_distance")=0.5,
             "Join different components within max_distance. Return number of successful joins.")
        .def("clean", &MeshFix::clean, "Run MeshFix degeneracy/intersection cleanup. Return native success.")
        .def("repair", &MeshFix::repair, py::kw_only(), py::arg("remove_small")=true,
             py::arg("fill_holes")=true, py::arg("clean")=true, py::arg("join_components")=false,
             py::arg("join_distance_threshold")=0.5,
             "Explicit comprehensive repair. Raises if requested geometric cleanup fails.");
}
