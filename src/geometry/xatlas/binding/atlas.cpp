// xatlas 图集对象及资源生命周期适配，保留上游许可。
/**
 * MIT License
 * 
 * Copyright (c) 2021 Markus Worchel
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "atlas.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <new>
#include <random>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

Atlas::Atlas()
{
    m_atlas = xatlas::Create();
    if (!m_atlas) throw std::bad_alloc();
}

Atlas::~Atlas()
{
    xatlas::Destroy(m_atlas);
}

void Atlas::addMesh(ContiguousArray<float> const&         positions,
                    ContiguousArray<std::uint32_t> const& indices,
                    std::optional<ContiguousArray<float>> normals,
                    std::optional<ContiguousArray<float>> uvs)
{
    // Perform sanity checks on the inputs
    checkShape("Position", positions, 3);
    checkShape("Index", indices, 3);
    if (normals)
    {
        checkShape("Normal", *normals, 3, positions.shape(0));
    }
    if (uvs)
    {
        checkShape("Texture coordinate", *uvs, 2, positions.shape(0));
    }

    if (!positions.shape(0) || !indices.shape(0) ||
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
    xatlas::MeshDecl meshDecl;

    meshDecl.vertexCount          = static_cast<std::uint32_t>(positions.shape(0));
    meshDecl.vertexPositionData   = positions.data();
    meshDecl.vertexPositionStride = sizeof(float) * 3; // X, Y, Z

    meshDecl.indexCount  = static_cast<std::uint32_t>(indices.size());
    meshDecl.indexData   = indices.data();
    meshDecl.indexFormat = xatlas::IndexFormat::UInt32;

    if (normals)
    {
        meshDecl.vertexNormalData   = normals->data();
        meshDecl.vertexNormalStride = sizeof(float) * 3;
    }

    if (uvs)
    {
        meshDecl.vertexUvData   = uvs->data();
        meshDecl.vertexUvStride = sizeof(float) * 2;
    }

    xatlas::AddMeshError error = xatlas::AddMesh(m_atlas, meshDecl);

    if (error != xatlas::AddMeshError::Success) {
        throw std::runtime_error("Adding mesh failed: " + std::string(xatlas::StringForEnum(error)));
    }
}

void Atlas::addUvMesh(ContiguousArray<float> const&            uvs,
                      ContiguousArray<std::uint32_t> const&    indices,
                      std::optional<ContiguousArray<uint32_t>> faceMaterials)
{
    // Perform sanity checks on the inputs
    checkShape("Texture coordinate", uvs, 2);
    checkShape("Index", indices, 3);
    if (faceMaterials)
    {
        checkShape("Face material ID", *faceMaterials, 1, indices.shape(0));
    }

    if (!uvs.shape(0) || !indices.shape(0) ||
        uvs.shape(0) > std::numeric_limits<uint32_t>::max() ||
        indices.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Invalid UV mesh size");
    for (py::ssize_t i = 0; i < uvs.size(); ++i)
        if (!std::isfinite(uvs.data()[i])) throw std::invalid_argument("Non-finite UV");
    for (py::ssize_t i = 0; i < indices.size(); ++i)
        if (indices.data()[i] >= static_cast<uint32_t>(uvs.shape(0)))
            throw std::invalid_argument("Index out of range");
    // Fill the mesh declaration
    xatlas::UvMeshDecl meshDecl;

    meshDecl.vertexCount  = static_cast<std::uint32_t>(uvs.shape(0));
    meshDecl.vertexUvData = uvs.data();
    meshDecl.vertexStride = sizeof(float) * 2; // U, V

    meshDecl.indexCount  = static_cast<std::uint32_t>(indices.size());
    meshDecl.indexData   = indices.data();
    meshDecl.indexFormat = xatlas::IndexFormat::UInt32;

    if (faceMaterials)
    {
        meshDecl.faceMaterialData = faceMaterials->data();
    }

    xatlas::AddMeshError error = xatlas::AddUvMesh(m_atlas, meshDecl);

    if (error != xatlas::AddMeshError::Success)
    {
        throw std::runtime_error("Adding mesh failed: " + std::string(xatlas::StringForEnum(error)));
    }
}

void Atlas::generate(xatlas::ChartOptions const& chartOptions, xatlas::PackOptions const& packOptions, bool verbose)
{
    // The upstream packer uses 32-bit dimensions, pixel counts and signed coordinates.
    const uint64_t padded = uint64_t(packOptions.resolution) + 2ULL * packOptions.padding;
    if (padded > 65535 || packOptions.maxChartSize > 65535 ||
        !std::isfinite(packOptions.texelsPerUnit) || packOptions.texelsPerUnit < 0)
        throw std::invalid_argument("Invalid atlas packing options");
    const float weights[] = {chartOptions.maxChartArea, chartOptions.maxBoundaryLength,
        chartOptions.normalDeviationWeight, chartOptions.roundnessWeight,
        chartOptions.straightnessWeight, chartOptions.normalSeamWeight,
        chartOptions.textureSeamWeight, chartOptions.maxCost};
    for (float weight : weights)
        if (!std::isfinite(weight)) throw std::invalid_argument("Non-finite chart option");
    xatlas::Generate(m_atlas, chartOptions, packOptions);

    if (verbose && m_atlas->atlasCount && m_atlas->utilization)
    {
        py::print("--- Generated Atlas ---");
        py::print("Utilization: " + std::to_string(m_atlas->utilization[0] * 100.f) + "%");
        py::print("Charts: " + std::to_string(m_atlas->chartCount));
        py::print("Size: " + std::to_string(m_atlas->width) + "x" + std::to_string(m_atlas->height));
        py::print("");
    }
}

MeshResult Atlas::getMesh(std::uint32_t index) const
{
    if (!m_atlas->meshes || index >= m_atlas->meshCount)
    {
        throw std::out_of_range("Mesh index " + std::to_string(index) + " out of bounds for atlas with " + std::to_string(m_atlas->meshCount) + " meshes.");
    }

    auto const& mesh = m_atlas->meshes[index];

    if (!m_atlas->width || !m_atlas->height || !mesh.vertexArray || !mesh.indexArray)
        throw std::runtime_error("Atlas output unavailable");
    py::array_t<std::uint32_t> mapping(py::array::ShapeContainer{mesh.vertexCount});
    py::array_t<float>         uvs(py::array::ShapeContainer{mesh.vertexCount, 2U});

    auto mapping_ = mapping.mutable_unchecked<1>();
    auto uvs_     = uvs.mutable_unchecked<2>();
    for (size_t v = 0; v < static_cast<size_t>(mesh.vertexCount); ++v)
    {
        auto const& vertex = mesh.vertexArray[v];

        mapping_(v) = vertex.xref;

        uvs_(v, 0) = vertex.uv[0] / m_atlas->width;
        uvs_(v, 1) = vertex.uv[1] / m_atlas->height;
    }

    py::array_t<std::uint32_t> indices(py::array::ShapeContainer{mesh.indexCount / 3, 3U});

    auto indices_ = indices.mutable_unchecked<2>();
    for (size_t f = 0; f < static_cast<size_t>(mesh.indexCount) / 3; ++f)
    {
        indices_(f, 0) = mesh.indexArray[f*3 + 0];
        indices_(f, 1) = mesh.indexArray[f*3 + 1];
        indices_(f, 2) = mesh.indexArray[f*3 + 2];
    }

    return std::make_tuple(mapping, indices, uvs);
}

VertexAssignment Atlas::getMeshVertexAssignment(std::uint32_t meshIndex) const
{
    if (!m_atlas->meshes || meshIndex >= m_atlas->meshCount)
    {
        throw std::out_of_range("Mesh index " + std::to_string(meshIndex) + " out of bounds for atlas with " + std::to_string(m_atlas->meshCount) + " meshes.");
    }

    auto const& mesh = m_atlas->meshes[meshIndex];

    if (mesh.vertexCount && !mesh.vertexArray) throw std::runtime_error("Atlas vertices unavailable");
    py::array_t<std::uint32_t> atlasIndex(py::array::ShapeContainer{mesh.vertexCount});
    py::array_t<std::uint32_t> chartIndex(py::array::ShapeContainer{mesh.vertexCount});
    auto atlasIndex_ = atlasIndex.mutable_unchecked<1>();
    auto chartIndex_ = chartIndex.mutable_unchecked<1>();
    for (size_t v = 0; v < static_cast<size_t>(mesh.vertexCount); ++v)
    {
        auto const& vertex = mesh.vertexArray[v];
        atlasIndex_(v) = vertex.atlasIndex;
        chartIndex_(v) = vertex.chartIndex;
    }

    return std::make_tuple(atlasIndex, chartIndex);
}

uint32_t Atlas::getMeshChartCount(std::uint32_t meshIndex) const
{
    if (!m_atlas->meshes || meshIndex >= m_atlas->meshCount)
        throw std::out_of_range("Mesh index " + std::to_string(meshIndex) + " out of bounds for atlas with " + std::to_string(m_atlas->meshCount) + " meshes.");

    auto const& mesh = m_atlas->meshes[meshIndex];

    return mesh.chartCount;
}

Chart Atlas::getMeshChart(std::uint32_t meshIndex, std::uint32_t chartIndex) const
{
    if (!m_atlas->meshes || meshIndex >= m_atlas->meshCount)
        throw std::out_of_range("Mesh index " + std::to_string(meshIndex) + " out of bounds for atlas with " + std::to_string(m_atlas->meshCount) + " meshes.");

    auto const& mesh = m_atlas->meshes[meshIndex];

    if (chartIndex >= mesh.chartCount)
        throw std::out_of_range("Chart index " + std::to_string(chartIndex) + " out of bounds for mesh with " + std::to_string(mesh.chartCount) + " charts.");

    if (!mesh.chartArray) throw std::runtime_error("Atlas charts unavailable");
    xatlas::Chart& chart = mesh.chartArray[chartIndex];
    if (chart.faceCount && !chart.faceArray) throw std::runtime_error("Atlas chart faces unavailable");
    py::array_t<std::uint32_t> faces(py::array::ShapeContainer{chart.faceCount});
    auto                       faces_ = faces.mutable_unchecked<1>();
    for (size_t i = 0; i < static_cast<size_t>(chart.faceCount); ++i)
    {
        faces_(i) = chart.faceArray[i];
    }

    Chart chart_;
    chart_.faces = faces;
    chart_.atlasIndex = chart.atlasIndex;
    chart_.type       = chart.type;
    chart_.material   = chart.material;

    return chart_;
}

float Atlas::getUtilization(std::uint32_t index) const
{
    if (index >= m_atlas->atlasCount)
    {
        throw std::out_of_range("Atlas index " + std::to_string(index) + " out of bounds.");
    }

    if (!m_atlas->utilization) throw std::runtime_error("Atlas utilization unavailable");
    return m_atlas->utilization[index];
}

py::array_t<std::uint8_t> Atlas::getChartImage(std::uint32_t index) const
{
    // Code inspired by xatlas::writeTga

    if (index >= m_atlas->atlasCount)
    {
        throw std::out_of_range("Atlas index " + std::to_string(index) + " out of bounds.");
    }

    if (!m_atlas->image || m_atlas->width == 0 || m_atlas->height == 0)
    {
        throw std::runtime_error("The atlas does not have an image.");
    }

    // Generate a color for each chart
    std::vector<std::array<uint8_t, 3>>         chartColors(m_atlas->chartCount);
    std::uniform_int_distribution<unsigned int> distribution(0, 254); // Original code uses `% 255`, which excludes 255
    constexpr unsigned int const                mix        = 192U;
    size_t                                      chartIndex = 0U;
    for (auto& color : chartColors)
    {
        std::default_random_engine engine(static_cast<unsigned int>(chartIndex++));
        color[0] = static_cast<std::uint8_t>((distribution(engine) + mix) * 0.5f) ;
        color[1] = static_cast<std::uint8_t>((distribution(engine) + mix) * 0.5f);
        color[2] = static_cast<std::uint8_t>((distribution(engine) + mix) * 0.5f);
    }

    // Fill an image with the chart colors
    py::array_t<std::uint8_t> image(py::array::ShapeContainer{ m_atlas->height, m_atlas->width, 3U });

    const size_t pixels = static_cast<size_t>(m_atlas->width) * m_atlas->height;
    if (pixels > std::numeric_limits<size_t>::max() / sizeof(uint32_t) / m_atlas->atlasCount)
        throw std::overflow_error("Atlas image size overflows");
    size_t offset = pixels * index;
    auto image_ = image.mutable_unchecked<3>();
    for (uint32_t y = 0; y < m_atlas->height; ++y)
    {
        for (uint32_t x = 0; x < m_atlas->width; ++x)
        {
            uint32_t const data = m_atlas->image[size_t(x) + size_t(y) * m_atlas->width + offset];

            if (data == 0)
            {
                image_(y, x, 0) = image_(y, x, 1) = image_(y, x, 2) = 0;
                continue;
            }

            const uint32_t chartIndex = data & xatlas::kImageChartIndexMask;
            if (data & xatlas::kImageIsPaddingBit)
            {
                image_(y, x, 0) = 0;
                image_(y, x, 1) = 0;
                image_(y, x, 2) = 255;
            }
            else if (data & xatlas::kImageIsBilinearBit)
            {
                image_(y, x, 0) = 0;
                image_(y, x, 1) = 255;
                image_(y, x, 2) = 0;
            }
            else
            {
                if (chartIndex >= chartColors.size()) throw std::runtime_error("Invalid chart index");
                auto color = chartColors[chartIndex];

                image_(y, x, 0) = color[0];
                image_(y, x, 1) = color[1];
                image_(y, x, 2) = color[2];
            }
        }
    }

    return image;
}

void Atlas::bind(py::module& m)
{
    py::class_<Chart>(m, "Chart", "单个 UV 图表的元数据。", py::module_local())
        .def(py::init<>(), "创建空图表元数据。")
        .def_property_readonly("faces", [](Chart const& self) { return self.faces; }, "图表包含的三角面索引。")
        .def_property_readonly("atlas_index", [](Chart const& self) { return self.atlasIndex; }, "所属图集的零基编号。")
        .def_property_readonly("type", [](Chart const& self) { return self.type; }, "图表参数化类型。")
        .def_property_readonly("material", [](Chart const& self) { return self.material; }, "材质编号。");

    py::class_<Atlas>(m, "Atlas", "管理 UV 图集与输入网格的原生对象。", py::module_local())
        .def(py::init<>(), "创建空图集。")
        .def("add_mesh", &Atlas::addMesh, py::arg("positions"), py::arg("indices"), py::arg("normals") = std::nullopt, py::arg("uvs") = std::nullopt, "添加三角网格。Args: positions 为顶点，indices 为零基面索引，normals 和 uvs 为可选法线和初始 UV。")
        .def("add_uv_mesh", &Atlas::addUvMesh, py::arg("uvs"), py::arg("indices"), py::arg("face_materials") = std::nullopt, "添加已有 UV 网格。Args: uvs 为纹理坐标，indices 为三角面，face_materials 为可选面材质编号。")
        .def("generate", &Atlas::generate, py::arg("chart_options") = xatlas::ChartOptions(), py::arg("pack_options") = xatlas::PackOptions(), py::arg("verbose") = false, "生成图集。Args: chart_options 为划分选项，pack_options 为打包选项，verbose 控制日志。")
        .def("get_mesh", &Atlas::getMesh, py::arg("mesh_index"), "返回指定 mesh_index 的顶点映射、面索引和 UV。")
        .def("get_mesh_vertex_assignment", &Atlas::getMeshVertexAssignment, py::arg("mesh_index"), "返回指定 mesh_index 的顶点图集分配。")
        .def("get_mesh_chart_count", &Atlas::getMeshChartCount, py::arg("mesh_index"), "返回指定 mesh_index 的图表数量。")
        .def("get_mesh_chart", &Atlas::getMeshChart, py::arg("mesh_index"), py::arg("chart_index"), "按 mesh_index 和 chart_index 获取图表。")
        .def("get_utilization", &Atlas::getUtilization, py::arg("atlas_index"), "按 atlas_index 获取空间利用率。")
        .def("get_chart_image", &Atlas::getChartImage, py::arg("atlas_index"), "按 atlas_index 获取图表图像，须开启 create_image。")
        .def_property_readonly("atlas_count", [](Atlas const& self) { return self.m_atlas->atlasCount; }, "图集数量。")
        .def_property_readonly("mesh_count", [](Atlas const& self) { return self.m_atlas->meshCount; }, "输入网格数量。")
        .def_property_readonly("chart_count", [](Atlas const& self) { return self.m_atlas->chartCount; }, "图表总数。")
        .def_property_readonly("width", [](Atlas const& self) { return self.m_atlas->width; }, "图集像素宽度。")
        .def_property_readonly("height", [](Atlas const& self) { return self.m_atlas->height; }, "图集像素高度。")
        .def_property_readonly("texels_per_unit", [](Atlas const& self) { return self.m_atlas->texelsPerUnit; }, "每单位长度的纹素数。")
        .def_property_readonly("utilization", [](Atlas const& self){ return self.getUtilization(0); }, "第一个图集空间利用率。")
        .def_property_readonly("chart_image", [](Atlas const& self){ return self.getChartImage(0); }, "第一个图集的图表图像。")

        // Convenience bindings
        .def("__len__", [](Atlas const& self) { return self.m_atlas->meshCount; }, "返回输入网格数量。")
        .def("__getitem__", &Atlas::getMesh, "按零基索引获取网格结果。");
}
