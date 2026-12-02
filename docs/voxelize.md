# CPU 三角网格表面体素化

`sindre_bind.voxelize.voxelize_surface` 使用 Tomas Akenine-Möller 的 Triangle-Box Overlap（SAT）算法，将三角网格表面转换为占用体素。

## 基本用法

```python
import numpy as np
from sindre_bind.voxelize import voxelize_surface

vertices = np.array([
    [0.1, 0.1, 0.5],
    [0.9, 0.1, 0.5],
    [0.1, 0.9, 0.5],
], dtype=np.float64)
faces = np.array([[0, 1, 2]], dtype=np.int64)

indices = voxelize_surface(
    vertices,
    faces,
    origin=(0, 0, 0),
    voxel_size=1.0,
    shape=(2, 2, 2),
)
```

默认返回字典序排列的稀疏 `(K,3)` int64 体素索引。设置 `return_dense=True` 时同时返回稠密 bool 数组。

## 坐标约定

- `origin` 是整个体素网格的最小角点。
- `voxel_size` 是每个立方体体素的边长。
- 每个轴的 `shape` 不超过 2^23，作为当前实现支持的坐标范围限制。
- 索引为 `(i,j,k)` 的体素范围是 `[origin + index * voxel_size, origin + (index + 1) * voxel_size]`。
- 三角面与体素边界接触也视为相交。
- 零面积三角形会被跳过。
- 重复命中会去重。

## 资源保护

- `max_candidate_tests` 限制所有三角形累计 SAT 候选体素数。
- `max_dense_voxels` 限制稠密 bool 网格的最大元素数。
- 对无法安全转换到支持的 SAT 坐标范围的相交三角形抛出异常，而不是溢出后继续计算。

## 算法边界

该模块只标记三角网格表面相交的体素，不填充实体内部，不修复自相交或非流形网格，也不推断网格是否封闭。内部填充属于独立算法，不与表面体素化混合。

## 精度验收

SAT 运算使用 float64，不再将顶点降为 float32。候选范围不添加固定绝对容差；闭区间接触仍计入占用。回归使用独立的有理数三角形裁剪算法与 SAT 输出逐体素对照，覆盖随机二进制有理数三角形、贴近边界和大索引平移。该方法仍是浮点几何算法，不能保证任意极端退化输入的数学精确谓词。
