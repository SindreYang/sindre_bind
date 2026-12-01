# Examples

安装 `sindre_bind` 后，从仓库根目录运行完整示例：

```bash
python examples/quickstart.py
```

示例会演示：

- `crypto.Crypto` 的内存加密和文件加密/解密；
- `gco.cut_general_graph` 的二标签图割；
- `meshfix.MeshFix` 补洞，并由调用方通过 NumPy 保存结果。

默认输出写入 `example_output/`，也可以指定目录：

```bash
python examples/quickstart.py --output ./tmp/sindre-bind-demo
```
