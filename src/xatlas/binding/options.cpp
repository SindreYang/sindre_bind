// 导出图表划分和打包选项。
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

#include "options.hpp"

#include <xatlas.h>

namespace py = pybind11;

void ChartOptions::bind(py::module& m)
{
    py::class_<xatlas::ChartOptions>(m, "ChartOptions", "UV 图表划分参数。", py::module_local())
        .def(py::init<>(), "创建默认选项。")
        .def_readwrite("max_chart_area", &xatlas::ChartOptions::maxChartArea, "图表面积上限。")
        .def_readwrite("max_boundary_length", &xatlas::ChartOptions::maxBoundaryLength, "图表边界长度上限。")
        .def_readwrite("normal_deviation_weight", &xatlas::ChartOptions::normalDeviationWeight, "法线偏差权重。")
        .def_readwrite("roundness_weight", &xatlas::ChartOptions::roundnessWeight, "圆整度权重。")
        .def_readwrite("straightness_weight", &xatlas::ChartOptions::straightnessWeight, "边界直线度权重。")
        .def_readwrite("normal_seam_weight", &xatlas::ChartOptions::normalSeamWeight, "法线接缝权重。")
        .def_readwrite("texture_seam_weight", &xatlas::ChartOptions::textureSeamWeight, "纹理接缝权重。")
        .def_readwrite("max_cost", &xatlas::ChartOptions::maxCost, "图表增长代价上限。")
        .def_readwrite("max_iterations", &xatlas::ChartOptions::maxIterations, "划分迭代次数上限。")
        .def_readwrite("use_input_mesh_uvs", &xatlas::ChartOptions::useInputMeshUvs, "是否使用输入网格 UV。")
        .def_readwrite("fix_winding", &xatlas::ChartOptions::fixWinding, "是否修正图表绕序。");
}

void PackOptions::bind(pybind11::module& m)
{
    py::class_<xatlas::PackOptions>(m, "PackOptions", "UV 图集打包参数。", py::module_local())
        .def(py::init<>(), "创建默认选项。")
        .def_readwrite("max_chart_size", &xatlas::PackOptions::maxChartSize, "图表最大像素尺寸，0 表示不限。")
        .def_readwrite("padding", &xatlas::PackOptions::padding, "图表之间的像素填充。")
        .def_readwrite("texels_per_unit", &xatlas::PackOptions::texelsPerUnit, "每单位长度的纹素数，0 表示自动估计。")
        .def_readwrite("resolution", &xatlas::PackOptions::resolution, "图集目标分辨率，0 表示按纹素密度自动确定。")
        .def_readwrite("bilinear", &xatlas::PackOptions::bilinear, "是否为双线性采样保留边距。")
        .def_readwrite("blockAlign", &xatlas::PackOptions::blockAlign, "是否对齐到 4×4 像素块。")
        .def_readwrite("bruteForce", &xatlas::PackOptions::bruteForce, "是否使用更慢的穷举打包。")
        .def_readwrite("create_image", &xatlas::PackOptions::createImage, "是否生成图表图像。")
        .def_readwrite("rotate_charts_to_axis", &xatlas::PackOptions::rotateChartsToAxis, "是否旋转图表至凸包主轴。")
        .def_readwrite("rotate_charts", &xatlas::PackOptions::rotateCharts, "是否允许旋转图表以改善打包。");
}
