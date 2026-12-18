bai-basalt 0.8.0  •  AI 700 / GB10 / Linux ARM64 / CUDA 13.4

本地五模型文本服务包。解压到空目录后运行 ./bai-basalt --check
用 ./bai-basalt --model /绝对路径/首片.gguf --port 18098 --ctx-size 8192 启动。
仅监听 127.0.0.1，接口为 /health、/v1/models 和 /v1/chat/completions，模型名 bai-basalt。
一次启动一个模型。包内不含权重。切换前先停止上一个进程。

沿用 0.7.4 服务包的后端（内部版本 0.7.3）
  Qwen4-35B-A3B UD-Q4_K_M 和 Qwen3.8-Flash-Next UD-IQ3_XXS
    使用 GGUF 首片，首次转换约需 34 / 80 GiB 空间，也可传已转换的文本 .basalt。
  MiniCPM5-15B-A2.5B Q4_K_M 和 Qwen3.6-35B-A3B UD-Q4_K_M
    使用原始 GGUF，调用内置 CUDA libllama。

DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS（0.8.0）
  Top-6，DSpark --spec 6，GB10 单会话。建议空闲内存至少 104 GiB，先使用 8192 上下文。
  已转换时直接传 --model /绝对路径/1214.basalt，保留配套 1214.basalt.engram.gguf。
  也可设置 BAI_BASALT_DEEPSEEK_PACK 指向对应的已转换 .basalt 后传入 GGUF 首片。
  若未指定已有缓存，首次用 GGUF 首片启动需完整六片与同目录的
  dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf，缓存位于 ~/.cache/BaiStudio/basalt-models。
  首次转换预留至少 166 GiB 可用空间，Engram 引用原第六片，勿移动或删除原文件。
  如需单独调用此分支的原生服务，在 deepseek 目录使用 ./python/bin/python3 -IBu serve/server.py --help。
