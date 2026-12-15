# GB10 上四款 GGUF 模型的单会话文本启动验收

2026 年 12 月 15 日，Ubuntu 26.04.1 LTS，Linux ARM64，NVIDIA GB10，119 GiB 统一内存，驱动 595.112.07，CUDA Toolkit 13.4.20261005。四款模型依次启动，使用同一个含空格路径的解压目录，工作目录另设。没有做并发、吞吐、长文本、工具调用、视觉或投机测试。

- 上游 main 为 `aaec0942c50a7c5877833cab6fc7a8b99df29564`，实测提交为 `df5fe2de26432993757fc98d83c113382bc17d3a`，CUDA libllama 为 `66e3a19cfd23fdc84235643b20a64272d55fc9c9`。
- 构建配方来自 BaiStudio `639493ccfa47b6bcead99b0c1ebb2659ac91cfdc`。使用已编译的 CMake 目标重新链接并调用 `package_basalt`，内置 Python 3.13.15。全量复建入口为 `uv run build bai-basalt --local-only`。
- 归档 `bai-basalt-0.7.3-linux-arm64-cuda-13.4.tar.gz` 共 743725338 字节，SHA-256 为 `f4d5fc3484369aa0d0037dd42b09a7bf0789abf6b3c396d589421713097d99ff`。

| 模型和量化 | 权重修订 | 计算路径 | 首次验收运行编号 |
| --- | --- | --- | --- |
| OpenBMB/MiniCPM5-15B-A2.5B-GGUF Q4_K_M | `31b5659f5a55e375305dae9ee500332eaac66560` | libllama CUDA | 1547162 |
| unsloth/Qwen3.6-35B-A3B-GGUF UD-Q4_K_M | `7cd8f365c8b323d065adecae3ca02eb897d120ea` | libllama CUDA | 1548907 |
| unsloth/Qwen4-35B-A3B-gguf UD-Q4_K_M | `731341e0cd3fb9d02b9ce54304a64b648b76e0f1` | Basalt qwen4exp | 1549860 |
| unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ3_XXS | `8b71b2f4e60951e2702b524476922f218b7252d1` | Basalt qwen4exp | 1551510 |

## 复现和结果

在引擎源码根目录设置 `PKG` 为解包目录的绝对路径，使用已有的本地权重。两个 qwen4exp 模型复用了已转换缓存，首次转换需额外空间和时间。Flash-Next 的四片转换记录为 79.935 GiB、705.1 秒。Qwen3.6 指定量化和 MiniCPM5 通过 Basalt 的分词、模板和服务层调用 libllama。

```sh
python -m unittest tools.gb10.test_service
python3 tools/gb10/test_package.py "$PKG" ~/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/q4-k-m/*Q4_K_M.gguf --restart
python3 tools/gb10/test_package.py "$PKG" ~/models/unsloth/Qwen3.6-35B-A3B-GGUF/ud-q4-k-m/*Q4_K_M.gguf
python3 tools/gb10/test_package.py "$PKG" ~/models/unsloth/Qwen4-35B-A3B-gguf/ud-q4-k-m/*00001*.gguf
python3 tools/gb10/test_package.py "$PKG" ~/models/unsloth/Qwen3.8-Flash-Next-GGUF/ud-iq3-xxs/*00001*.gguf
```

每次以 8192 上下文启动并探活 10 次，错误 JSON 返回 400。关闭思考，温度 0，最多 64 个 token，询问 2 加 2。四款的普通和 SSE 响应均为 `4`，结束原因为 `stop`。清空日志后仍能写入，MiniCPM5 重启和既有日志文件回退通过。见[测试输出](smoke.txt)、[运行日志中的服务事件](service.txt)和[本地输入摘要](weights.sha256)。

早期提交 `7c51e5dba34e5ee60934f3ead44a85dc39acb8fc` 的 Qwen4 在其他任务同时运行时被 systemd-oomd 终止，最后一次心跳为 55 秒，独立复测成功。当前版本按共享内存请求专家缓存，并允许从磁盘读取其余专家。该策略下两款模型均成功启动，未测量最小可用内存，不能据此保证高负载下的启动成功率。
