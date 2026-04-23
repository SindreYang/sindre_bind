#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
测试 meshfix 模块的各项功能

依赖：
    - numpy
    - sindre_bind.meshfix（编译后的 C++ 扩展模块）
    - 测试文件 ./test_data/0.ply（可选）
"""

import os
import sys
import numpy as np

# 添加项目根目录到 Python 路径（根据需要调整）
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 导入 meshfix 模块（根据实际编译后的模块名调整）

from sindre_bind import meshfix
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def test_mesh_fix_numpy():
    """测试 mesh_fix 函数（numpy 数组版本）"""
    vertices = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float64)
    faces = np.array([[0,1,2],[0,2,3],[0,3,1],[1,2,3]], dtype=np.int32)

    # 测试 mesh_from_numpy + mesh_to_numpy
    mesh_id = meshfix.mesh_from_numpy(vertices, faces)
    print("Created mesh id:", mesh_id)
    v2, f2 = meshfix.mesh_to_numpy(mesh_id)
    print("Back to numpy:", v2.shape, f2.shape)
    meshfix.release_mesh(mesh_id)

    vertices = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float64)
    faces = np.array([[0,1,2],[0,2,3],[0,3,1],[1,2,3]], dtype=np.int32)

    mesh_id = meshfix.mesh_from_numpy(vertices, faces)
    print("Created mesh id:", mesh_id)

    #逐步测试
    try:
        print("Testing remove_small_components...")
        result = meshfix.remove_small_components(mesh_id)
        print("remove_small_components returned:", result)
    except Exception as e:
        print("remove_small_components failed:", e)

    try:
        print("Testing fill_holes...")
        result = meshfix.fill_holes(mesh_id)
        print("fill_holes returned:", result)
    except Exception as e:
        print("fill_holes failed:", e)

    try:
        print("Testing clean_mesh...")
        result = meshfix.clean_mesh(mesh_id)
        print("clean_mesh returned:", result)
    except Exception as e:
        print("clean_mesh failed:", e)

    meshfix.release_mesh(mesh_id)




    print("\n[测试] mesh_fix (numpy 数组版本)")

    # 创建一个简单的四面体网格（可能存在问题：法向不一致、无孔洞）
    vertices = np.array([[0, 0, 0],
                         [1, 0, 0],
                         [0, 1, 0],
                         [0, 0, 1]], dtype=np.float64)
    faces = np.array([[0, 1, 2],
                      [0, 2, 3],
                      [0, 3, 1],
                      [1, 2, 3]], dtype=np.int32)
    

        

    print(f"原始网格: {vertices.shape[0]} 顶点, {faces.shape[0]} 面")

    try:
        # 一键修复
        fixed_vertices, fixed_faces = meshfix.mesh_fix(vertices, faces)
        print(f"修复后网格: {fixed_vertices.shape[0]} 顶点, {fixed_faces.shape[0]} 面")
        print("✓ 测试通过")
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False


def test_file_fix():
    """测试 file_fix 函数（直接修复文件）"""
    print("\n[测试] file_fix (文件版本)")

    # 使用现有的测试文件（如果存在）
    input_file = os.path.join(os.path.dirname(__file__), "test_data", "0.ply")
    output_file = os.path.join(os.path.dirname(__file__), "out_test_fixed.ply")

    if not os.path.exists(input_file):
        print(f"⚠ 跳过测试：测试文件不存在 {input_file}")
        return True  # 不算失败

    try:
        status = meshfix.file_fix(input_file, output_file, "ply")
        print(f"修复状态: {status}")
        if os.path.exists(output_file):
            print("✓ 测试通过")
            # 清理临时文件
            os.remove(output_file)
            return True
        else:
            print("✗ 测试失败：输出文件未创建")
            return False
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False


def test_load_and_save():
    """测试 load_mesh 和 save_mesh 函数"""
    print("\n[测试] load_mesh / save_mesh")

    input_file = os.path.join(os.path.dirname(__file__), "test_data", "0.ply")
    if not os.path.exists(input_file):
        print(f"⚠ 跳过测试：测试文件不存在 {input_file}")
        return True

    try:
        # 加载网格
        vertices, faces = meshfix.load_mesh(input_file, "ply")
        print(f"加载网格: {vertices.shape[0]} 顶点, {faces.shape[0]} 面")

        # 保存到临时文件
        output_file = os.path.join(os.path.dirname(__file__), "test_save.ply")
        status = meshfix.save_mesh(vertices, faces, output_file, "ply")
        print(f"保存状态: {status}")

        if os.path.exists(output_file):
            os.remove(output_file)
            print("✓ 测试通过")
            return True
        else:
            print("✗ 测试失败：输出文件未创建")
            return False
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False


def test_mesh_context_manager():
    """测试 Mesh 上下文管理器（自动资源管理）"""
    print("\n[测试] Mesh 上下文管理器")

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    try:
        with meshfix.Mesh(vertices, faces) as mesh:
            print(f"网格 ID: {mesh.id}")
            mesh.remove_small_components()
            mesh.fill_holes()
            mesh.clean()
            # 可选：翻转法向
            # mesh.flip_normals()
            v_out, f_out = mesh.to_numpy()
            print(f"转换后: {v_out.shape[0]} 顶点, {f_out.shape[0]} 面")
        print("✓ 测试通过")
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False


def test_edge_cases():
    """测试边界情况"""
    print("\n[测试] 边界情况")
    all_passed = True

    # 1. 空网格
    try:
        vertices = np.empty((0, 3), dtype=np.float64)
        faces = np.empty((0, 3), dtype=np.int32)
        fixed_vertices, fixed_faces = meshfix.mesh_fix(vertices, faces)
        print("✓ 空网格测试通过")
    except Exception as e:
        print(f"✗ 空网格测试失败: {e}")
        all_passed = False

    # 2. 无效维度（顶点数组形状错误）
    try:
        vertices = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)  # 形状 (3,2)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        meshfix.mesh_fix(vertices, faces)
        print("✗ 无效顶点数组测试失败（应该抛出异常）")
        all_passed = False
    except Exception:
        print("✓ 无效顶点数组测试通过（正确抛出异常）")

    # 3. 无效的顶点索引（超出范围）
    try:
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        faces = np.array([[0, 1, 3]], dtype=np.int32)  # 索引 3 超出范围
        meshfix.mesh_fix(vertices, faces)
        print("✗ 无效索引测试失败（应该抛出异常）")
        all_passed = False
    except Exception:
        print("✓ 无效索引测试通过（正确抛出异常）")

    return all_passed


def main():
    """运行所有测试"""
    print("=" * 60)
    print("meshfix 模块功能测试")
    print("=" * 60)

    tests = [
        test_mesh_fix_numpy,
        test_file_fix,
        test_load_and_save,
        test_mesh_context_manager,
        test_edge_cases,
    ]

    results = []
    for test in tests:
        results.append(test())

    passed = sum(results)
    failed = len(results) - passed

    print("\n" + "=" * 60)
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)