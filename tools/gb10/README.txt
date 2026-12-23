bai-basalt 0.8.3  •  AI 700 / GB10 / Linux ARM64 / CUDA 13.4

本地五模型服务包。解压到空目录后运行 ./bai-basalt --check
用 ./bai-basalt --model /绝对路径/首片.gguf --port 18098 --ctx-size 8192 启动。
仅监听 127.0.0.1，接口为 /health、/v1/models 和 /v1/chat/completions，模型名 bai-basalt。
一次启动一个模型。包内不含权重。切换前先停止上一个进程。

GGUF 转换缓存（0.8.3 起可指定目录）
  --cache-dir "/数据盘/模型缓存" 指定转换文件、锁和临时目录的位置。相对路径以启动目录为准。
  省略时沿用 ~/.cache/BaiStudio/basalt-models。切换目录不会搬移已有缓存。
  直接加载 .basalt、使用 BAI_BASALT_DEEPSEEK_PACK 或调用 libllama 时不创建转换缓存。

沿用 0.7.4 服务包的后端（内部版本 0.7.3）
  Qwen4-35B-A3B UD-Q4_K_M 和 Qwen3.8-Flash-Next UD-IQ3_XXS
    使用 GGUF 首片，首次转换约需 34 / 80 GiB 空间，也可传已转换的文本 .basalt。
  MiniCPM5-15B-A2.5B Q4_K_M 和 Qwen3.6-35B-A3B UD-Q4_K_M
    使用原始 GGUF，调用内置 CUDA libllama。

Qwen4-35B-A3B UD-Q4_K_M 图像与视频（0.8.2 起）
  ./bai-basalt --model /绝对路径/首片.gguf
  同目录依次匹配 mmproj-BF16.gguf、mmproj-F16.gguf、mmproj.gguf，也可显式传 --mmproj 文件。
  --vision auto 自动识别；dynamic 要求有投影；off 保留文本模式。原生 .basalt 读取内置投影。
  有投影时默认 --max-context 262144 --max-running 8 --kv-pool full --kv int8
  --resident-budget-gib 6 --ple-io ram --vision dynamic --reasoning-effort none，
  有 MTP 时默认 --spec 6 --suffix-draft 0。--ctx-size 和 --max-context 设置相同的上限。
  首次多模态转换建议额外预留 38 GiB 磁盘空间。内存不足时可调低上下文、并发或用 --kv-pool on。
  服务就绪以 /health 的 loaded=true 为准。向 /v1/chat/completions 发送 image_url 或 video_url，
  可用 data URL。包内含 FFmpeg 共享库，支持 H.264、HEVC、MPEG-4 等视频解码，不处理音轨。

Qwen4-35B-A3B UD-Q4_K_M 推测解码（0.8.1 起）
  ./bai-basalt --model /绝对路径/首片.gguf --spec 6
  窗口为 2 至 8，文本模式默认关闭，传 0、1 显式关闭。优先提取 GGUF 内嵌的单层 MTP。
  无内嵌层时，在同目录查找 mtp-Qwen4-35B-A3B-Q8_0.gguf 并核对模型名称与尺寸。
  首次转换建议预留 36 GiB。主干转换日志中的 left out 表示分离草稿层，随后写入 mtp/ 区段。
  普通与 MTP 缓存分开保存，窗口切换复用同一 MTP 缓存。直接传 .basalt 时须已含 MTP。

DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS（0.8.0 起）
  Top-6，DSpark --spec 6，GB10 单会话。建议空闲内存至少 104 GiB，先使用 8192 上下文。
  已转换时直接传 --model /绝对路径/1214.basalt，保留配套 1214.basalt.engram.gguf。
  也可设置 BAI_BASALT_DEEPSEEK_PACK 指向对应的已转换 .basalt 后传入 GGUF 首片。
  若未指定已有缓存，首次用 GGUF 首片启动需完整六片与同目录的
  dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf。
  首次转换预留至少 166 GiB 可用空间，Engram 引用原第六片，勿移动或删除原文件。
  如需单独调用此分支的原生服务，在 deepseek 目录使用 ./python/bin/python3 -IBu serve/server.py --help。
