# 统一内存下缩短映射专家预热对首条回答的影响

2026 年 12 月 16 日，GB10，Linux ARM64，Ubuntu 26.04.1 LTS，驱动 595.112.07，CUDA 13.4，119 GiB 统一内存。未更改功耗设置，nvidia-smi 的当前、默认及强制功耗上限均返回 N/A。只比较单会话首次启动。已有转换缓存，未清空系统页缓存，机器存在其他负载。两个模型的部分专家映射在 SSD，不能将结果外推到全驻留、其他机器或并发吞吐。

## 方法

- A 为已发布的 0.7.3 解压包，源码 df5fe2de26432993757fc98d83c113382bc17d3a。B 为同一包的副本，仅替换 bin/basalt，源码 758f9911946bf573fe5b613cdbb4d82c82d22c59。每条记录有二进制 SHA-256。
- 仅当 qwen4exp 使用单槽、无对等 GPU、统一内存和文件映射专家且不另驻留 CPU 专家时，将两次内部预热上限改为 257、129。保留末尾一个 token，原 8192 上下文下为 8190、4353。真实请求仍由原分块策略决定。
- 每次新进程，固定上下文 8192、关闭投机、映射专家、请求 4096 个缓存槽并禁用自适应交换。使用相同的包内专家排序，按专家实际大小，Qwen4 两臂都分配 4804 槽、8.78 GiB，Flash-Next 都分配 5307 槽、10.16 GiB。完整权重摘要见 [首轮验收](../20261215/weights.sha256)。
- 每 50 毫秒探活，立即发请求，客户端按单调时钟记录进程启动到健康接口返回 200、进程启动到首个非空 SSE 内容、各请求发出到首个非空内容三种时间。温度 0，关闭思考。先问 2 加 2，再给 320 个 Green. 后问 8 减 3。所有 24 个回答分别为 4、5，均收到 stop 和结束帧。只检查这两道题的贪心文本一致性，未验证所有 token 的数值一致性。
- 执行顺序为 Qwen4、Flash-Next、Qwen4 复测。每组按 ABBA 交替，测试脚本见提交 31d7578332ac5a35f059421731dbe5b4721a54fe 的 tools/gb10/check_startup.py。以下命令从源码根目录执行，A 和 B 为上述解压目录，结果目录应尚不存在。

~~~sh
c++ -std=c++17 tools/gb10/test_warm_prompt.cpp -o /tmp/test_warm_prompt && /tmp/test_warm_prompt
python3 tools/gb10/check_startup.py "$A" "$B" ~/models/unsloth/Qwen4-35B-A3B-gguf/ud-q4-k-m/*00001*.gguf qwen4-first
python3 tools/gb10/check_startup.py "$A" "$B" ~/models/unsloth/Qwen3.8-Flash-Next-GGUF/ud-iq3-xxs/*00001*.gguf flash
python3 tools/gb10/check_startup.py "$A" "$B" ~/models/unsloth/Qwen4-35B-A3B-gguf/ud-q4-k-m/*00001*.gguf qwen4-repeat
~~~

## 结果

下表为从启动到客户端收到首字的秒数。原始记录保留客户端输出并附对应进程启动时间、可用内存、专家放置和预热日志摘录。预热日志仅用于诊断。

| 实测记录 | A1 | B1 | B2 | A2 | A 均值 | B 均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen4 UD-Q4_K_M](Qwen4.jsonl) | 13.818 | 13.835 | 44.622 | 12.950 | 13.384 | 29.229 |
| [Flash-Next UD-IQ3_XXS](Qwen3.8.jsonl) | 33.499 | 19.579 | 17.629 | 35.429 | 34.464 | 18.604 |
| [Qwen4 原配置复测](repeat.jsonl) | 14.083 | 9.832 | 11.541 | 14.852 | 14.468 | 10.687 |

Flash-Next 在本次交替测试下平均缩短 46.0%。Qwen4 首轮第三次运行的预热日志为 27.3 秒，可能与文件页回收、其他任务竞争有关，没有证据确定单一原因。保留慢样本后，Qwen4 两组合并均值从 13.926 秒升至 19.957 秒。此次不将新策略晋级封版，不报告稳定提速或内存节省。
