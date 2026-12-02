"""几何处理算法的惰性加载入口。"""
from importlib import import_module

__all__ = ["meshfix","mmgs","instant_meshes","pymcubes","voxelize","xatlas","mesh_inpaint","rasterizer"]


def __getattr__(name):
    """按名称加载并缓存公开几何模块。

    Args:
        name: 模块名称。

    Returns:
        对应子模块。

    Raises:
        AttributeError: 名称未导出。
    """
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(f'.{name}', __name__)
    globals()[name] = module
    return module


def __dir__():
    """列出包的可访问属性。

    Returns:
        排序后的属性名。
    """
    return sorted(set(globals()) | set(__all__))
