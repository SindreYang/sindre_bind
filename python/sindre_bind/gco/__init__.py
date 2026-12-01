"""GCO 旧导入路径的兼容模块。

新代码使用 sindre_bind.optimization.gco，原生模块只加载一次。"""
import sys
from importlib import import_module

_impl = import_module('sindre_bind.optimization.gco')
sys.modules[__name__ + '.gco'] = import_module('sindre_bind.optimization.gco.gco')
sys.modules[__name__] = _impl
