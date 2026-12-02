"""原生优化求解器的惰性加载入口。"""
from importlib import import_module

__all__ = ['gco', 'trws', 'qpbo', 'lsa_tr', 'region_push_relabel', 'srmp', 'touch_expand', 'densecrf', 'lkh', 'GCO', 'GraphCut', 'OptimizationResult']


def __getattr__(name):
    """按名称加载求解器模块或统一接口。
    
    Args:
        name: 导出名称。
    
    Returns:
        模块、类或结果类型。
    
    Raises:
        AttributeError: 名称不存在时。
    """
    if name in ('gco', 'trws', 'qpbo', 'lsa_tr', 'region_push_relabel', 'srmp', 'touch_expand', 'densecrf', 'lkh'):
        value = import_module(f'.{name}', __name__)
    elif name == 'GCO':
        value = import_module('.gco', __name__).GCO
    elif name in ('GraphCut', 'OptimizationResult'):
        value = getattr(import_module('.pairwise', __name__), name)
    else:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    globals()[name] = value
    return value


def __dir__():
    """列出模块可访问属性。
    
    Returns:
        排序后的名称列表。
    """
    return sorted(set(globals()) | set(__all__))
