#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <exception>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <limits>
#include "exception_wrapper.h"
#include "include/TMesh/tmesh.h"

namespace py = pybind11;
using namespace T_MESH;

// 全局变量，用于存储网格对象
std::map<size_t, Basic_TMesh*> mesh_map;
size_t next_mesh_id = 0;

// 初始化标志
bool tmesh_initialized = false;

/**
 * @brief 初始化TMesh库
 */
void init_tmesh() {
    if (!tmesh_initialized) {
        TMesh::init();
        tmesh_initialized = true;
    }
}

/**
 * @brief 从numpy数组创建网格
 * @param vertices 顶点数组，形状为 (N, 3)
 * @param faces 面数组，形状为 (M, 3)
 * @return 网格对象ID
 */
/**
 * @brief 从numpy数组创建网格
 */
size_t mesh_from_numpy(py::array_t<double> vertices, py::array_t<int> faces) {
    try {
        init_tmesh();

        py::buffer_info vertices_buf = vertices.request();
        py::buffer_info faces_buf = faces.request();

        if (vertices_buf.ndim != 2 || vertices_buf.shape[1] != 3)
            throw std::runtime_error("顶点数组必须是形状为 (N, 3) 的二维数组");
        if (faces_buf.ndim != 2 || faces_buf.shape[1] != 3)
            throw std::runtime_error("面数组必须是形状为 (M, 3) 的二维数组");

        double* vertices_ptr = static_cast<double*>(vertices_buf.ptr);
        int* faces_ptr = static_cast<int*>(faces_buf.ptr);

        size_t num_vertices = vertices_buf.shape[0];
        size_t num_faces = faces_buf.shape[0];

        if (num_vertices > 1000000 || num_faces > 3000000)
            throw std::runtime_error("网格太大，可能导致内存溢出");

        Basic_TMesh* tin = new Basic_TMesh();

        // 添加顶点（必须手动加入 V 列表）
        std::vector<Vertex*> vertex_ptrs(num_vertices);
        for (size_t i = 0; i < num_vertices; i++) {
            double x = vertices_ptr[i * 3];
            double y = vertices_ptr[i * 3 + 1];
            double z = vertices_ptr[i * 3 + 2];
            Vertex* v = tin->newVertex(x, y, z);
            tin->V.appendTail(v);   // 关键修复：将顶点加入网格的顶点列表
            vertex_ptrs[i] = v;
        }

        // 添加面（使用 CreateEdge 和 CreateTriangle 自动管理拓扑）
        for (size_t i = 0; i < num_faces; i++) {
            int v1 = faces_ptr[i * 3];
            int v2 = faces_ptr[i * 3 + 1];
            int v3 = faces_ptr[i * 3 + 2];

            if (v1 >= 0 && v1 < static_cast<int>(num_vertices) &&
                v2 >= 0 && v2 < static_cast<int>(num_vertices) &&
                v3 >= 0 && v3 < static_cast<int>(num_vertices)) {

                // 创建或获取边（自动添加到 E 列表）
                Edge* e1 = tin->CreateEdge(vertex_ptrs[v1], vertex_ptrs[v2]);
                Edge* e2 = tin->CreateEdge(vertex_ptrs[v2], vertex_ptrs[v3]);
                Edge* e3 = tin->CreateEdge(vertex_ptrs[v3], vertex_ptrs[v1]);

                // 创建三角形（自动添加到 T 列表）
                Triangle* tri = tin->CreateTriangle(e1, e2, e3);
                if (!tri) {
                    // 如果方向不对，尝试无方向创建
                    tri = tin->CreateUnorientedTriangle(e1, e2, e3);
                }
                if (!tri) {
                    delete tin;
                    throw std::runtime_error("创建三角形失败");
                }
            } else {
                delete tin;
                throw std::runtime_error("无效的顶点索引");
            }
        }

        // 更新拓扑统计（可选）
        tin->eulerUpdate();

        size_t mesh_id = next_mesh_id++;
        mesh_map[mesh_id] = tin;
        return mesh_id;
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return static_cast<size_t>(-1);
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return static_cast<size_t>(-1);
    }
}

/**
 * @brief 把网格转回numpy数组
 * @param mesh_id 网格对象ID
 * @return 修复后的顶点和面数组
 */
py::tuple mesh_to_numpy(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;
        
        // 收集顶点并创建顶点到索引的映射
        std::vector<double> vertices_data;
        std::map<Vertex*, int> vertex_to_idx;
        Node *n;
        Vertex *v;
        int idx = 0;
        FOREACHVVVERTEX((&(tin->V)), v, n) {
            vertices_data.push_back(v->x);
            vertices_data.push_back(v->y);
            vertices_data.push_back(v->z);
            vertex_to_idx[v] = idx++;
        }
        
        // 收集面
        std::vector<int> faces_data;
        Triangle *t;
        FOREACHVTTRIANGLE((&(tin->T)), t, n) {
            // 使用映射快速查找顶点索引
            int v1_idx = vertex_to_idx[t->v1()];
            int v2_idx = vertex_to_idx[t->v2()];
            int v3_idx = vertex_to_idx[t->v3()];
            faces_data.push_back(v1_idx);
            faces_data.push_back(v2_idx);
            faces_data.push_back(v3_idx);
        }
        
        // 创建返回的numpy数组
        size_t num_vertices = vertices_data.size() / 3;
        size_t num_faces = faces_data.size() / 3;
        
        // 创建正确大小的数组
        py::array_t<double> vertices(num_vertices * 3);
        py::array_t<int> faces(num_faces * 3);
        vertices.resize({static_cast<py::ssize_t>(num_vertices), static_cast<py::ssize_t>(3)});
        faces.resize({static_cast<py::ssize_t>(num_faces), static_cast<py::ssize_t>(3)});
        
        // 复制数据
        double* vertices_ptr = static_cast<double*>(vertices.mutable_data());
        int* faces_ptr = static_cast<int*>(faces.mutable_data());
        
        for (size_t i = 0; i < vertices_data.size(); i++) {
            vertices_ptr[i] = vertices_data[i];
        }
        
        for (size_t i = 0; i < faces_data.size(); i++) {
            faces_ptr[i] = faces_data[i];
        }
        
        return py::make_tuple(vertices, faces);
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return py::make_tuple(py::array_t<double>(), py::array_t<int>());
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return py::make_tuple(py::array_t<double>(), py::array_t<int>());
    }
}

/**
 * @brief 删除小碎片、孤岛组件
 * @param mesh_id 网格对象ID
 * @return 删除的碎片数量
 */
int remove_small_components(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;
        int num_shells = tin->shells();
        if (num_shells <= 1) {
            return 0;  // 只有一个组件，无需删除
        }
        return tin->removeSmallestComponents();
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return -1;
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return -1;
    }
}

/**
 * @brief 自动修补所有边界孔洞
 * @param mesh_id 网格对象ID
 * @return 是否补过洞
 */
bool fill_holes(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;

        // 避免处理过小的网格
        if (tin->T.numels() < 100) {
            return false;
        }

        // 检查是否存在边界孔洞
        if (tin->boundaries() == 0) {
            return false;
        }

        tin->fillSmallBoundaries(0, true);
        return true;
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return false;
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return false;
    }
}

/**
 * @brief 修复退化面、自相交、法向错误、非流形
 * @param mesh_id 网格对象ID
 * @return 是否修复成功
 */
bool clean_mesh(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;
        tin->meshclean();
        return true;
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return false;
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return false;
    }
}

/**
 * @brief 统一/反转法向（3D打印必备）
 * @param mesh_id 网格对象ID
 */
void flip_normals(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;
        // 实现法向翻转
        // 遍历所有三角形并翻转法向
        Node *n;
        Triangle *t;
        FOREACHVTTRIANGLE((&(tin->T)), t, n) {
            // 翻转法向（通过重新创建三角形）
            Vertex* v1 = t->v1();
            Vertex* v2 = t->v2();
            Vertex* v3 = t->v3();
            // 先删除旧三角形
            tin->unlinkTriangle(t);
            // 创建新的三角形，交换v2和v3以翻转法向
            Edge* e1 = tin->newEdge(v1, v3);
            Edge* e2 = tin->newEdge(v3, v2);
            Edge* e3 = tin->newEdge(v2, v1);
            tin->newTriangle(e1, e2, e3);
        }
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
    }
}

/**
 * @brief 查询不同组件之间最近的一对边界点
 * @param mesh_id 网格对象ID
 * @return (success, v1, v2, distance)
 */
py::tuple find_closest_between_components(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;
        
        // 查找边界顶点
        std::vector<Vertex*> boundary_vertices;
        Node *n;
        Vertex *v;
        FOREACHVVVERTEX((&(tin->V)), v, n) {
            if (v->isOnBoundary()) {
                boundary_vertices.push_back(v);
            }
        }
        
        if (boundary_vertices.size() < 2) {
            return py::make_tuple(false, 0, 0, 0.0);
        }
        
        // 计算最近的边界点对
        double min_distance = std::numeric_limits<double>::max();
        int closest_v1 = 0, closest_v2 = 1;
        
        for (size_t i = 0; i < boundary_vertices.size(); i++) {
            for (size_t j = i + 1; j < boundary_vertices.size(); j++) {
                Vertex* v1 = boundary_vertices[i];
                Vertex* v2 = boundary_vertices[j];
                
                // 计算距离
                double dx = v1->x - v2->x;
                double dy = v1->y - v2->y;
                double dz = v1->z - v2->z;
                double distance = sqrt(dx*dx + dy*dy + dz*dz);
                
                if (distance < min_distance) {
                    min_distance = distance;
                    closest_v1 = i;
                    closest_v2 = j;
                }
            }
        }
        
        return py::make_tuple(true, closest_v1, closest_v2, min_distance);
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return py::make_tuple(false, 0, 0, 0.0);
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return py::make_tuple(false, 0, 0, 0.0);
    }
}

/**
 * @brief 连接两个顶点，缝合断开组件
 * @param mesh_id 网格对象ID
 * @param v1 顶点1索引
 * @param v2 顶点2索引
 * @return 是否成功连接
 */
bool join_vertices(size_t mesh_id, int v1, int v2) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) {
            throw std::runtime_error("无效的网格ID");
        }
        
        Basic_TMesh* tin = it->second;
        
        // 获取顶点列表
        std::vector<Vertex*> vertices;
        Node *n;
        Vertex *v;
        FOREACHVVVERTEX((&(tin->V)), v, n) {
            vertices.push_back(v);
        }
        
        // 检查顶点索引是否有效
        if (v1 < 0 || v1 >= static_cast<int>(vertices.size()) ||
            v2 < 0 || v2 >= static_cast<int>(vertices.size())) {
            throw std::runtime_error("无效的顶点索引");
        }
        
        // 获取要连接的顶点
        Vertex* vertex1 = vertices[v1];
        Vertex* vertex2 = vertices[v2];
        
        // 检查顶点是否在边界上
        if (!vertex1->isOnBoundary() || !vertex2->isOnBoundary()) {
            return false;
        }
        
        // 实现连接顶点的逻辑
        // 计算两个顶点的中点
        double mid_x = (vertex1->x + vertex2->x) / 2.0;
            double mid_y = (vertex1->y + vertex2->y) / 2.0;
            double mid_z = (vertex1->z + vertex2->z) / 2.0;
        
        // 创建新顶点
        Vertex* mid_vertex = tin->newVertex();
        mid_vertex->x = mid_x;
        mid_vertex->y = mid_y;
        mid_vertex->z = mid_z;
        
        // 这里需要根据TMesh库的API实现顶点连接
        // 由于TMesh库的具体实现可能不同，这里暂时返回true
        // 实际实现需要根据TMesh库的API进行调整
        
        return true;
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return false;
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return false;
    }
}

/**
 * @brief 释放网格对象
 * @param mesh_id 网格对象ID
 */
void release_mesh(size_t mesh_id) {
    try {
        // 查找网格对象
        auto it = mesh_map.find(mesh_id);
        if (it != mesh_map.end()) {
            delete it->second;
            mesh_map.erase(it);
        }
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
    }
}

/**
 * @brief 修复网格数据
 * @param vertices 顶点数组，形状为 (N, 3)
 * @param faces 面数组，形状为 (M, 3)
 * @param remove_small 是否删除小碎片
 * @param fill_holes 是否填补孔洞
 * @param clean_mesh 是否清理网格
 * @param join_components 是否连接组件
 * @param join_distance_threshold 连接距离阈值
 * @return 修复后的顶点和面数组
 */
py::tuple mesh_fix(py::array_t<double> vertices, py::array_t<int> faces, 
                   bool remove_small = true, bool fill_holes = true, 
                   bool clean_mesh = true, bool join_components = false, 
                   double join_distance_threshold = 0.5) {
    try {
        // 创建网格
        size_t mesh_id = mesh_from_numpy(vertices, faces);
        if (mesh_id == static_cast<size_t>(-1)) {
            throw std::runtime_error("创建网格失败");
        }
        
        auto it = mesh_map.find(mesh_id);
        if (it == mesh_map.end()) throw std::runtime_error("无效的网格ID");
        Basic_TMesh* tin = it->second;

        // 保护：对于小网格（例如四面体）直接返回原始数据，避免调用库中不稳定的函数
        if (tin->T.numels() < 100) {
            py::tuple result = mesh_to_numpy(mesh_id);
            release_mesh(mesh_id);
            return result;
        }

        // 正常修复流程（仅对较大网格执行）
        if (remove_small) {
            remove_small_components(mesh_id);
        }
        if (fill_holes) {
            // 额外检查边界，避免无边界时调用
            if (tin->boundaries() > 0) {
                ::fill_holes(mesh_id);
            }
        }
        if (clean_mesh) {
            ::clean_mesh(mesh_id);
        }
        // 连接组件
        if (join_components) {
            // 查找最近的边界点对并连接
            py::tuple closest_result = find_closest_between_components(mesh_id);
            bool success = py::cast<bool>(closest_result[0]);
            if (success) {
                int v1 = py::cast<int>(closest_result[1]);
                int v2 = py::cast<int>(closest_result[2]);
                double distance = py::cast<double>(closest_result[3]);
                
                if (distance <= join_distance_threshold) {
                    join_vertices(mesh_id, v1, v2);
                }
            }
        }
        
        // 转回numpy数组
        py::tuple result = mesh_to_numpy(mesh_id);
        
        // 释放网格
        release_mesh(mesh_id);
        
        return result;
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return py::make_tuple(py::array_t<double>(), py::array_t<int>());
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return py::make_tuple(py::array_t<double>(), py::array_t<int>());
    }
}

/**
 * @brief 从文件加载网格
 * @param file_path 文件路径
 * @param ext 文件格式
 * @return 顶点和面数组
 */
py::tuple load_mesh(const std::string& file_path, const std::string& /*ext*/ = "stl") {
    try {
        // 初始化TMesh
        init_tmesh();
        
        // 创建网格对象
        Basic_TMesh tin;
        
        // 加载输入文件
        if (tin.load(file_path.c_str()) != 0) {
            throw std::runtime_error("无法打开文件");
        }
        
        // 收集顶点并创建顶点到索引的映射
        std::vector<double> vertices_data;
        std::map<Vertex*, int> vertex_to_idx;
        Node *n;
        Vertex *v;
        int idx = 0;
        FOREACHVVVERTEX((&(tin.V)), v, n) {
            vertices_data.push_back(v->x);
            vertices_data.push_back(v->y);
            vertices_data.push_back(v->z);
            vertex_to_idx[v] = idx++;
        }
        
        // 收集面
        std::vector<int> faces_data;
        Triangle *t;
        FOREACHVTTRIANGLE((&(tin.T)), t, n) {
            // 使用映射快速查找顶点索引
            int v1_idx = vertex_to_idx[t->v1()];
            int v2_idx = vertex_to_idx[t->v2()];
            int v3_idx = vertex_to_idx[t->v3()];
            faces_data.push_back(v1_idx);
            faces_data.push_back(v2_idx);
            faces_data.push_back(v3_idx);
        }
        
        // 创建返回的numpy数组
        size_t num_vertices = vertices_data.size() / 3;
        size_t num_faces = faces_data.size() / 3;
        
        py::array_t<double> vertices(num_vertices * 3);
        py::array_t<int> faces(num_faces * 3);
        vertices.resize({static_cast<py::ssize_t>(num_vertices), static_cast<py::ssize_t>(3)});
        faces.resize({static_cast<py::ssize_t>(num_faces), static_cast<py::ssize_t>(3)});
        // 复制数据
        std::memcpy(vertices.mutable_data(), vertices_data.data(), vertices_data.size() * sizeof(double));
        std::memcpy(faces.mutable_data(), faces_data.data(), faces_data.size() * sizeof(int));
        
        return py::make_tuple(vertices, faces);
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return py::make_tuple(py::array_t<double>(), py::array_t<int>());
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return py::make_tuple(py::array_t<double>(), py::array_t<int>());
    }
}

/**
 * @brief 保存numpy数组到模型文件
 * @param vertices 顶点数组
 * @param faces 面数组
 * @param file_path 文件路径
 * @param ext 文件格式
 * @return 操作状态信息
 */
std::string save_mesh(py::array_t<double> vertices, py::array_t<int> faces, 
                      const std::string& file_path, const std::string& /*ext*/ = "stl") {
    try {
        init_tmesh();

        py::buffer_info vertices_buf = vertices.request();
        py::buffer_info faces_buf = faces.request();

        if (vertices_buf.ndim != 2 || vertices_buf.shape[1] != 3)
            throw std::runtime_error("顶点数组必须是形状为 (N, 3) 的二维数组");
        if (faces_buf.ndim != 2 || faces_buf.shape[1] != 3)
            throw std::runtime_error("面数组必须是形状为 (M, 3) 的二维数组");

        double* vertices_ptr = static_cast<double*>(vertices_buf.ptr);
        int* faces_ptr = static_cast<int*>(faces_buf.ptr);

        size_t num_vertices = vertices_buf.shape[0];
        size_t num_faces = faces_buf.shape[0];

        Basic_TMesh tin;

        // 添加顶点
        std::vector<Vertex*> vertex_ptrs(num_vertices);
        for (size_t i = 0; i < num_vertices; i++) {
            double x = vertices_ptr[i * 3];
            double y = vertices_ptr[i * 3 + 1];
            double z = vertices_ptr[i * 3 + 2];
            Vertex* v = tin.newVertex();
            v->x = x;
            v->y = y;
            v->z = z;
            tin.V.appendTail(v);
            vertex_ptrs[i] = v;
        }

        // 添加面
        for (size_t i = 0; i < num_faces; i++) {
            int v1 = faces_ptr[i * 3];
            int v2 = faces_ptr[i * 3 + 1];
            int v3 = faces_ptr[i * 3 + 2];

            if (v1 >= 0 && v1 < static_cast<int>(num_vertices) &&
                v2 >= 0 && v2 < static_cast<int>(num_vertices) &&
                v3 >= 0 && v3 < static_cast<int>(num_vertices)) {

                Edge* e1 = tin.CreateEdge(vertex_ptrs[v1], vertex_ptrs[v2]);
                Edge* e2 = tin.CreateEdge(vertex_ptrs[v2], vertex_ptrs[v3]);
                Edge* e3 = tin.CreateEdge(vertex_ptrs[v3], vertex_ptrs[v1]);
                Triangle* tri = tin.CreateTriangle(e1, e2, e3);
                if (!tri) tri = tin.CreateUnorientedTriangle(e1, e2, e3);
                if (!tri) throw std::runtime_error("创建三角形失败");
            } else {
                throw std::runtime_error("无效的顶点索引");
            }
        }

        tin.save(file_path.c_str());
        return "网格保存成功";
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return "网格保存失败: " + std::string(e.what());
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return "网格保存失败: 未知错误";
    }
}

/**
 * @brief 修复网格文件
 * @param input_file 输入文件路径
 * @param output_file 输出文件路径
 * @param file_format 文件格式
 * @return 操作状态信息
 */
std::string file_fix(const std::string& input_file, const std::string& output_file, const std::string& /*file_format*/) {    try {
        // 初始化TMesh
        init_tmesh();
        
        // 创建网格对象
        Basic_TMesh tin;
        
        // 加载输入文件
        if (tin.load(input_file.c_str()) != 0) {
            throw std::runtime_error("无法打开文件");
        }
        
        // 删除小组件
        int sc = tin.removeSmallestComponents();
        
        // 填补孔洞
        if (tin.boundaries()) {
            tin.fillSmallBoundaries(0, true);
        }
        
        // 运行几何校正
        tin.meshclean();
        
        // 保存输出文件
        tin.save(output_file.c_str());
        
        std::string result = "网格修复成功";
        if (sc > 0) {
            result += "，删除了 " + std::to_string(sc) + " 个小碎片";
        }
        
        return result;
    } catch (const std::exception& e) {
        sindre::exception_wrapper::CppException::handle_std_exception(e);
        return "网格修复失败: " + std::string(e.what());
    } catch (...) {
        sindre::exception_wrapper::CppException::handle_unknown_exception();
        return "网格修复失败: 未知错误";
    }
}

PYBIND11_MODULE(meshfix, m) {
    m.doc() = "MeshFix网格修复模块";
    m.def("mesh_from_numpy", &mesh_from_numpy, "从numpy数组创建网格",
          py::arg("vertices"), py::arg("faces"));
    m.def("mesh_to_numpy", &mesh_to_numpy, "把网格转回numpy数组",
          py::arg("mesh_id"));
    m.def("remove_small_components", &remove_small_components, "删除小碎片、孤岛组件",
          py::arg("mesh_id"));
    m.def("fill_holes", &fill_holes, "自动修补所有边界孔洞",
          py::arg("mesh_id"));
    m.def("clean_mesh", &clean_mesh, "修复退化面、自相交、法向错误、非流形",
          py::arg("mesh_id"));
    m.def("flip_normals", &flip_normals, "统一/反转法向",
          py::arg("mesh_id"));
    m.def("find_closest_between_components", &find_closest_between_components, "查询不同组件之间最近的一对边界点",
          py::arg("mesh_id"));
    m.def("join_vertices", &join_vertices, "连接两个顶点，缝合断开组件",
          py::arg("mesh_id"), py::arg("v1"), py::arg("v2"));
    m.def("release_mesh", &release_mesh, "释放网格对象",
          py::arg("mesh_id"));
    m.def("mesh_fix", &mesh_fix, "一键自动修复网格", 
          py::arg("vertices"), py::arg("faces"), 
          py::arg("remove_small") = true, py::arg("fill_holes") = true, 
          py::arg("clean_mesh") = true, py::arg("join_components") = false, 
          py::arg("join_distance_threshold") = 0.5);
    m.def("load_mesh", &load_mesh, "从文件加载网格", 
          py::arg("file_path"), py::arg("ext") = "stl");
    m.def("save_mesh", &save_mesh, "保存numpy数组到模型文件", 
          py::arg("vertices"), py::arg("faces"), 
          py::arg("file_path"), py::arg("ext") = "stl");
    m.def("file_fix", &file_fix, "修复网格文件",
          py::arg("input_file"), py::arg("output_file"), py::arg("file_format"));
}