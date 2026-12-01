# 本地 Qwen 转写

输入 MP4、M4A、WAV 等文件，程序用 PyAV 解封装音轨，转成 16 kHz 单声道后交给 **Qwen3-ASR-1.7B**。可以用命令行、本地上传页，或在 Windows 按住快捷键说话。模型首次下载后，媒体和文本的推理都在本机完成。

## 安装

需要 Python 3.12。下面是 Windows PowerShell 的 NVIDIA CUDA 安装方式。GPU 模式需要支持 BF16，CPU 模式可以用 CPU 版 PyTorch 并传入 `--device cpu`。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
# 使用网页或 Windows 听写时安装
& $py -m pip install -r requirements-ui.txt
```

## 文件转写和 Windows 听写

```powershell
& $py -m qwen_transcriber file .\video.mp4 --out .\transcript.json
& $py -m qwen_transcriber web
& $py -m qwen_transcriber dictate
```

网页地址为 `http://127.0.0.1:7860`。上传一个音频或视频，点击提交即可查看全文。多音轨文件可在命令行通过 `--audio-track 1` 选择第二条音轨。JSON 包含原始文字及分块时间，时间字段表示输入音频区间。

听写启动后，切换到要输入文字的应用，按住 **F8** 说话，松手后一次性识别并输入。处理期间切换窗口时，文字只显示在终端。可用 `--key 9` 改用 F9，所选功能键本身也会被当前应用收到。按 Ctrl+C 退出监听。

默认从 Hugging Face 下载固定版本的权重。已有权重时传入 `--checkpoint .\models\qwen17`，直接使用本地目录。Windows 遇到 `os error 1455` 时，可以把已下载的单文件权重无损分片，再将分片目录传给 `--checkpoint`。先为原模型保留完整的配置与 tokenizer 文件。

```powershell
$weight = ".\models\qwen17\model.safetensors"
$sha = (Get-FileHash -Algorithm SHA256 $weight).Hash.ToLowerInvariant()
& $py experiments/shard_safetensors_local.py .\models\qwen17 .\models\qwen17-sharded --source-sha256 $sha
& $py -m qwen_transcriber file .\video.mp4 --checkpoint .\models\qwen17-sharded
```

## 可选的场景纠错

在 [ModelScope 下载 Qwen3.5-2B Q4_K_M GGUF](https://modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF)，从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下载 Windows x64 CPU 版。在一个终端启动本地纠错服务。实测使用 b12892 和 CPU 推理。

```powershell
.\llama-server.exe -m .\models\Qwen3.5-2B-Q4_K_M.gguf -c 2048 -np 1 -b 128 -ub 128 -ngl 0 -t 6 --host 127.0.0.1 --port 8123 --reasoning off --no-repack
```

另开一个终端，激活同一 Python 环境或重新设置 `$py`。

```powershell
& $py -m qwen_transcriber file .\video.mp4 --correct --context "机器人研发，术语：具身智能、数据闭环" --out .\transcript.json
& $py -m qwen_transcriber correct .\raw.txt --context "团队周报" --out .\review.json
& $py -m qwen_transcriber dictate --correct --context "机器人研发"
```

纠错模型只提出 `old` 和 `new`。程序在原文中定位唯一匹配，生成从 0 开始的 Unicode 字符区间 `[start, end)`，验证后从右向左替换。例子 `{"start":3,"end":7,"old":"声情并帽","new":"声情并茂"}`。JSON 同时保留原文、修订文本、已应用的编辑及被拒绝的提议。纠错默认关闭。长文按约 200 字一段校对，编辑位置统一指向完整原文。

Windows 同时运行两个模型需要足够的可提交内存。本机联调使用了以下低内存设置，先启动网页完成一次转写，再启动纠错服务。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':16:8'
$env:TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT = '64'
& $py -m qwen_transcriber web --correct --chunk-seconds 30 --checkpoint .\models\qwen17-sharded
```

内存仍不足时可以先转写，把原稿保存为 UTF-8 文本，转写进程退出后再启动纠错服务运行 `correct`。

四模型转写与 2B 纠错实测见 [实验记录](experiments/README.md)。代码采用 MIT 许可，模型权重由各上游仓库提供并适用各自许可。
