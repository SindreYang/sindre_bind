"""检查实际安装的 Python 包及原生扩展是否提供中文运行时文档。"""

import importlib
import inspect
import re

import pytest


CHINESE = re.compile(r"[\u3400-\u9fff]")
MODULES = {
    "sindre_bind": (),
    "sindre_bind.geometry": (),
    "sindre_bind.geometry.voxelize": ("voxelize_surface",),
    "sindre_bind.geometry._libvoxelize": ("voxelize_surface",),
    "sindre_bind.optimization.densecrf": ("DenseCRF",),
    "sindre_bind.optimization._densecrf": ("DenseCRF",),
    "sindre_bind.geometry.instant_meshes": ("remesh",),
    "sindre_bind.geometry._instant_meshes": ("remesh",),
    "sindre_bind.optimization.lkh": ("solve_tsp",),
    "sindre_bind.optimization._lkh": ("solve_problem",),
    "sindre_bind.geometry.xatlas": ("parametrize", "Atlas", "ChartOptions", "PackOptions"),
    "sindre_bind.geometry._xatlas": ("parametrize", "Atlas", "ChartOptions", "PackOptions", "Chart"),
    "sindre_bind.geometry.pymcubes": ("marching_cubes", "smooth", "smooth_constrained", "smooth_gaussian", "signed_distance_function"),
    "sindre_bind.geometry._pymcubes": ("marching_cubes",),
    "sindre_bind.geometry.mesh_inpaint": ("inpaint_vertex_attributes", "inpaint_face_attributes", "inpaint_labels", "inpaint_probabilities", "inpaint_texture", "inpaint_vertex_colors"),
    "sindre_bind.geometry._mesh_inpaint": ("inpaint", "inpaint_labels", "from_texture"),
    "sindre_bind.geometry.rasterizer": ("RasterResult", "rasterize", "interpolate", "project_to_mesh", "fuse_multiview", "render_multiview", "bake_attributes", "bake_texture", "rasterize_batch"),
    "sindre_bind.geometry._rasterizer": ("rasterize", "accumulate_pixels"),
    "sindre_bind.crypto": ("Crypto",),
    "sindre_bind.geometry.meshfix": ("MeshFix", "mesh_fix"),
    "sindre_bind.geometry.meshfix.meshfix": ("MeshFix",),
    "sindre_bind.geometry.mmgs": ("remesh",),
    "sindre_bind.geometry.mmgs._mmgs": ("remesh",),
    "sindre_bind.optimization": ("GraphCut", "OptimizationResult"),
    "sindre_bind.optimization.gco": ("GCO", "PyGcoError", "ShapeMismatchError",
        "DataTypeNotSupportedError", "IndexOutOfBoundError", "cut_general_graph",
        "cut_grid_graph", "cut_grid_graph_simple", "get_images_edges_vh", "get_images_edges_diag"),
    "sindre_bind.optimization.gco.gco": ("GCO", "get_images_edges_vh", "get_images_edges_diag"),
    "sindre_bind.optimization.trws": ("solve",),
    "sindre_bind.optimization.trws._trws": ("solve",),
    "sindre_bind.optimization.qpbo": ("solve", "QPBOResult"),
    "sindre_bind.optimization.qpbo._qpbo": ("solve",),
    "sindre_bind.optimization.lsa_tr": ("solve",),
    "sindre_bind.optimization.lsa_tr._lsa_tr": ("solve",),
    "sindre_bind.optimization.srmp": ("solve", "solve_pairwise"),
    "sindre_bind.optimization.srmp._srmp": ("solve", "solve_pairwise"),
    "sindre_bind.optimization.touch_expand": ("solve", "TouchExpandResult"),
    "sindre_bind.optimization.touch_expand._touch_expand": ("solve",),
    "sindre_bind.optimization.region_push_relabel": ("solve",),
    "sindre_bind.optimization.region_push_relabel._region_push_relabel": ("solve",),
}


def check_doc(obj, name):
    """检查对象具有可读的中文文档。

    Args:
        obj: 待检查的模块、类、函数、方法或属性。
        name: 用于定位失败的对象名称。
    """
    doc = inspect.getdoc(obj) or ""
    assert CHINESE.search(doc), f"{name}: 缺少中文运行时文档"


@pytest.mark.parametrize("module_name", MODULES)
def test_runtime_docstrings(module_name):
    """检查实际安装包的公开对象及原生导出。

    Args:
        module_name: 待检查的模块导入路径。
    """
    classic = module_name.rsplit(".", 1)[-1].lstrip("_")
    if classic in {"densecrf", "instant_meshes", "lkh"}:
        import os
        if importlib.util.find_spec("sindre_bind." + ("geometry" if classic == "instant_meshes" else "optimization") + "._" + classic) is None:
            if os.environ.get("SINDRE_REQUIRE_CLASSICS") == "1":
                pytest.fail("required backend is missing: " + classic)
            pytest.skip("optional backend not staged: " + classic)
    if "region_push_relabel" in module_name:
        module = pytest.importorskip(module_name, exc_type=ImportError)
    else:
        module = importlib.import_module(module_name)
    check_doc(module, module_name)
    for name in MODULES[module_name]:
        obj = getattr(module, name)
        check_doc(obj, f"{module_name}.{name}")
        if inspect.isclass(obj):
            for member, value in vars(obj).items():
                if member.startswith("_"):
                    if member != "__init__" or not inspect.isroutine(value):
                        continue
                    # dataclass 自动生成的构造函数及内建描述符不属于自行维护代码。
                    if hasattr(obj, "__dataclass_fields__"):
                        continue
                if inspect.isroutine(value) or isinstance(value, (property, staticmethod, classmethod)):
                    check_doc(value, f"{module_name}.{name}.{member}")
