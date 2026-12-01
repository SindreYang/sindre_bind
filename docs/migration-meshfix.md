# MeshFix 接口精简（下一次不兼容版本）

`mesh_fix(vertices, faces, ...)` 的原参数仍然可用。精细控制改用：

```python
from sindre_bind.meshfix import MeshFix

mesh = MeshFix(vertices, faces)
mesh.fill_holes()
vertices, faces = mesh.to_numpy()
```

- 旧 `Mesh` 和全局 ID API 删除。不要再使用 `release()` 或上下文管理器；对象自身拥有 C++ 网格。
- `load_mesh/save_mesh/file_fix` 删除。使用应用自己的读写库；先读入数组，再运行算法，再独立保存。
- `flip_normals` 删除，可由调用方使用 `faces[:, ::-1].copy()` 完成。
- 手动查找/连接边界顶点改成 `join_components(max_distance=...)`，搜索和连接不再跨 Python 调用暴露临时索引。
- `remove_small_components()` 原有默认语义仍为仅保留最大组件；可指定 `min_area` 避免删除其他正常组件。
- 构造对象不改变网格；首次原生算法所需的拓扑规范化不可避免。补洞不会额外运行综合清理。
- 底层 TMesh 传统文件 IO 源码仍保留，因为其中包含内核需要的拓扑算法，但不再由 Python 扩展暴露。
- 这是公共接口不兼容变更，应在下一次 minor 版本发布，不能作为 1.1.0 的无说明替换。
