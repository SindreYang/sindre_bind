# 上游来源与许可

本模块保留 Tomas Akenine-Möller 的 AABB-triangle overlap / Triangle-Box Overlap 测试实现，使用分离轴定理（SAT）判断三角形与轴对齐体素盒是否相交。

- 原始算法代码目录：https://fileadmin.cs.lth.se/cs/Personal/Tomas_Akenine-Moller/code/
- 上游函数：`triBoxOverlap`
- 原始发布记录：2001-03-05；2001-06-18 调整测试顺序以提升速度
- 原始代码许可：MIT，许可文本随本模块保存在 `LICENSE.tribox2`

`tribox2.h` 来自 SindreYang/sindre_ext 的 `library/libvoxelize`，其算法源头及作者署名保持不变。本模块仅将原有 Cython 调用改为 pybind11/C++20 边界，并补充网格坐标转换、输入验证、资源预算和 NumPy 输出。

本模块只做三角形表面体素化，不执行实体内部填充，也不自动封闭网格。

精度适配：将上游 SAT 的浮点类型由 float 提升为 double，保留原有 13 个分离轴、测试顺序和作者署名。候选体素范围按闭区间精确计算，不额外扩大固定容差。此适配不保证任意浮点退化输入上的精确谓词。
