# 本地 Qwen 转写

输入 MP4、M4A、WAV 等文件，程序用 PyAV 解封装音轨，转成 16 kHz 单声道后交给 **Qwen3-ASR-1.7B**。也可以切换到 **Whisper large-v3-turbo**，在 Windows 按住快捷键时看到实时听写预览。模型首次下载后，推理在本机完成。

## 安装

需要 Python 3.12。下面是 Windows PowerShell 的 NVIDIA CUDA 安装方式。GPU 模式需要支持 BF16，CPU 模式可以用 CPU 版 PyTorch 并传入 `--device cpu`。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
# 使用网页或 Windows 听写时安装
& $py -m pip install -r requirements-ui.txt
# 选择 Whisper Turbo 时安装
& $py -m pip install -r requirements-whisper.txt
```

只使用 Whisper Turbo 听写时，只需安装 `requirements-ui.txt` 和 `requirements-whisper.txt`。Windows GPU 版会查找 wheel 安装的 CUDA 12 DLL，也支持系统已有的 CUDA 12 运行库。CUDA 运行库要求见 [faster-whisper 安装说明](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/README.md#gpu)。

## 文件转写和 Windows 听写

Windows 桌面窗口使用 Python 自带的 Tkinter，可从项目目录启动。

```powershell
& .\.venv\Scripts\pythonw.exe -m qwen_transcriber.desktop
```

在「键盘听写」里选模型和快捷键，点「启动听写」。「文件转写」支持选择音视频、复制文字和保存 TXT。勾选「启用本地纠错」后可填写场景和术语。桌面端的预加载和纠错需要使用 `--runtime` 指定运行目录。

在「文件转写」点「添加文件…」，一次可多选音视频，也可分次加入。开始后按列表顺序处理。点击任意已完成的文件可查看、复制或单独保存其转写稿。「打包下载 ZIP」会按文件名导出已完成的 UTF-8 文本，同名时自动编号。启用纠错时，ZIP 使用纠错后的文字，界面仍可逐个查看和保存原稿。单个文件失败时继续处理其余文件，停止后仍可导出已完成的结果。

点「批量下载抖音音频…」，粘贴多行抖音链接或分享文案，选择保存目录后点「下载音频」。工具通过 SnapTik 获取视频，再从视频提取实际音轨（AAC/MP3 无损封装，其他格式转为 WAV），以标题和视频 ID 命名，在每批独立目录保存 `metadata.csv` 和 `metadata.json`，包含标题、实际音频时长（秒）、原视频链接和音频完整路径。点击列表中的项目可查看其链接、路径或失败原因。网络或网站解析失败的项目会单独标记，后面的链接继续处理。

也可以点下载窗口右上角的「从收藏夹导入…」：

1. 点「扫码登录 / 刷新收藏夹」，在程序打开的 Edge / Chrome 抖音官方页面用手机扫码并确认。已登录时会复用本机登录状态。
2. 左侧显示收藏夹名称和条目数量，勾选一个或多个收藏夹，也可全选。
3. 点「获取所选收藏夹的视频」，读取全部分页，按视频 ID 去重；右侧可查看标题，点选条目可查看原链接。
4. 点「加入下载列表」，与已粘贴的链接合并，再点「下载音频」。之后继续「加入文件转写」和打包导出。

收藏夹导入需要 `requirements-ui.txt` 中的 Playwright，优先使用电脑已有的 Edge / Chrome。登录状态仅保存在 `%LOCALAPPDATA%\LocalQwenTranscriber\douyin-browser`，不需要手动复制 Cookie，也不会进入音频元数据或 ZIP。关闭导入窗口会关闭这次登录浏览器，保留登录状态供下次使用。图文条目暂不送入音频转写。读取失败、登录失效或分页异常时会明确报错，不会把不完整列表当作导入成功；可重新扫码或刷新后重试。

实现参考抖音网页自己的收藏夹请求及公开项目的协议说明：[收藏夹接口](https://github.com/JoeanAmier/TikTokDownloader/blob/master/src/interface/collects.py)、[官方页面采集思路](https://github.com/mlbb229229-create/douyin-favorites-mcp)、[本地登录状态与增量同步](https://github.com/tars1230/douyin-favorites-to-knowledge)。本项目仅接入收藏夹到视频链接的流程。

下载后可直接「打包音频和元数据」，也可点「加入文件转写」。下载的音频转写成功后，会自动在音频旁保存同名最终 TXT、`.raw.txt` 原始转写和 `.report.json` 完整报告（包含纠错修改及拒绝记录），并为元数据补充 `transcript_path`、`raw_transcript_path` 和 `report_path`。这类文件的「打包下载 ZIP」包含 `audio/`、`transcripts/`、`raw_transcripts/`、`reports/` 和两份元数据表，压缩包内的路径使用相对路径。旧批次没有审计文件时仍可导出。重新添加原下载目录的音频时，也会读取旁边的元数据。音频下载依赖 SnapTik 当时的可用性，下载的音频会由本机解码验证。不要把网站的「仅音频」配乐文件当作视频音轨：它可能只包含背景音乐，长度和内容均与视频不同。只有图表画面而没有口播的视频，需要另做画面文字提取，语音转写不能读取画面。

点击「预加载」会把当前选中的转写模型加载到 GPU。勾选「启用本地纠错」时，也会把纠错模型加载到 GPU。同一个转写进程服务于文件转写和键盘听写，停止或关闭窗口后仍保留。要换用另一种转写模型，先点「卸载模型」释放显存，再选择新模型。

例如运行目录为 `D:\asr-runtime`，将客户端 Python 环境建在 `.venv` 并安装 `requirements-ui.txt` 和 `requirements-whisper.txt`。将 Windows vLLM 安装在 `vllm-windows-runtime/.venv`，Windows CUDA 纠错程序及 DLL 放在 `correction-runtime/llama-cuda`，纠错权重保存为 `correction-runtime/qwen3.5-2b-q4.gguf`。从项目目录启动。

```powershell
& D:\asr-runtime\.venv\Scripts\python.exe -m qwen_transcriber.desktop --runtime D:\asr-runtime
```

```powershell
& $py -m qwen_transcriber file .\video.mp4 --out .\transcript.json
& $py -m qwen_transcriber web
& $py -m qwen_transcriber dictate
& $py -m qwen_transcriber dictate --model whisper-turbo
```

网页地址为 `http://127.0.0.1:7860`。上传一个音频或视频，点击提交即可查看全文。文件和网页模式也接受 `--model whisper-turbo`。多音轨文件可在命令行通过 `--audio-track 1` 选择第二条音轨。JSON 中千问的时间字段表示输入分块区间，Whisper 则输出模型估计的语音段时间。

听写启动后，切换到要输入文字的应用，按住 **F8** 说话。千问在松手后整段识别。Whisper Turbo 在按住时用最近 12 秒内的音频显示临时预览，松手后以完整录音生成最终文本并输入一次。可以加 `--batch` 让 Whisper 也走松手后识别。选用 `--correct` 时，纠错只应用于最终文本。

显示浮窗时，原应用继续保持输入焦点。缺少 Tk 时，预览显示在终端。提交时如果焦点已切到另一个窗口，最终文字只显示在终端。可用 `--key 9` 改用 F9，所选功能键本身也会被当前应用收到。按 Ctrl+C 退出监听。

首次运行时会从 Hugging Face 下载所选模型，之后复用本地缓存。已有权重时可用 `--checkpoint` 指向本地目录，Whisper 使用含 `model.bin` 的 CTranslate2 模型目录。Windows 加载千问遇到 `os error 1455` 时，可以把已下载的单文件权重无损分片，再将分片目录传给 `--checkpoint`。先为原模型保留完整的配置与 tokenizer 文件。

```powershell
$weight = ".\models\qwen17\model.safetensors"
$sha = (Get-FileHash -Algorithm SHA256 $weight).Hash.ToLowerInvariant()
& $py experiments/shard_safetensors_local.py .\models\qwen17 .\models\qwen17-sharded --source-sha256 $sha
& $py -m qwen_transcriber file .\video.mp4 --checkpoint .\models\qwen17-sharded
```

这里的 Whisper 实时预览通过定期重跑最近一段音频实现，文字会随新音频更新。全双工语音对话允许助手在听你说话的同时开口和被打断，适用于会说话的助手。当前听写的交互是说话、看文字、松手提交。[Whisper 实时封装参考](https://github.com/ufal/whisper_streaming) · [Moshi 全双工语音论文](https://kyutai.org/assets/pdfs/Moshi.pdf)

## Windows 原生 vLLM 千问听写

千问 1.7B 也可以通过本机 vLLM 的 `/v1/realtime` WebSocket 听写。客户端在按住 F8 时持续发送音频，收到临时文字后更新浮窗，松手后提交最终稿。实测使用 [SystemPanic 的 Windows vLLM 0.32.0 构建](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.32.0) 和原版 [Qwen3-ASR-1.7B 权重](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)。这个构建以约 5 秒音频为一段，松手时会处理剩余音频。

在独立 Python 环境中安装 Windows vLLM 和音频依赖，启动服务。以下是本机验证使用的单流、低显存配置。若同一台 Windows 机器上出现 Triton `ptxas` 的 `Missing .version directive` 错误，检查临时 PTX 文件是否在调用汇编器前已关闭。本机使用 Triton 3.8.0.post29，在隔离环境中加上关闭文件后通过了测试。

```powershell
$env:VLLM_WORKER_MULTIPROC_METHOD = 'spawn'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
$arch = '{"architectures":["Qwen3ASRRealtimeGeneration"]}'
vllm serve Qwen/Qwen3-ASR-1.7B --host 127.0.0.1 --port 18817 --served-model-name qwen17 --hf-overrides $arch --dtype bfloat16 --max-model-len 1024 --max-num-seqs 1 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.66 --enforce-eager --attention-backend TRITON_ATTN --mm-encoder-attn-backend TORCH_SDPA --skip-mm-profiling
```

在听写客户端环境中安装 WebSocket 依赖，并切到项目目录启动听写。

```powershell
& $py -m pip install "websockets>=15,<17"
& $py -m qwen_transcriber dictate --model qwen17 --vllm-port 18817
```

## 可选的场景纠错

在 [ModelScope 下载 Qwen3.5-2B Q4_K_M GGUF](https://modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF)，从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases/tag/b12892) 下载 Windows x64 CUDA 版和对应的 CUDA DLL。在一个终端启动本地纠错服务。

```powershell
.\llama-server.exe -m .\models\Qwen3.5-2B-Q4_K_M.gguf -c 1536 -np 1 -b 128 -ub 128 --cache-ram 0 -ngl all --device CUDA0 --fit off --override-tensor token_embd.weight=CUDA0 -t 4 --host 127.0.0.1 --port 8123 --reasoning off --no-repack
```

另开一个终端，激活同一 Python 环境或重新设置 `$py`。

```powershell
& $py -m qwen_transcriber file .\video.mp4 --correct --context "机器人研发，术语：具身智能、数据闭环" --out .\transcript.json
& $py -m qwen_transcriber correct .\raw.txt --context "团队周报" --out .\review.json
& $py -m qwen_transcriber dictate --correct --context "机器人研发"
```

纠错模型只提出 `old` 和 `new`。程序在原文中定位唯一匹配，生成从 0 开始的 Unicode 字符区间 `[start, end)`，验证后从右向左替换。例子 `{"start":3,"end":7,"old":"声情并帽","new":"声情并茂"}`。JSON 同时保留原文、修订文本、已应用的编辑及被拒绝的提议。纠错默认关闭。长文按约 200 字一段校对，编辑位置统一指向完整原文。

Windows 同时运行两个模型需要足够的显存。8 GB 显卡可为 vLLM 指定较小的 KV 缓存，例如 `--kv-cache-memory-bytes 167772160`。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':16:8'
$env:TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT = '64'
& $py -m qwen_transcriber web --correct --chunk-seconds 30 --checkpoint .\models\qwen17-sharded
```

显存不足时可以先转写并保存原稿，卸载转写模型后再运行 `correct`。

四模型转写与 2B 纠错实测见 [实验记录](experiments/README.md)。代码采用 MIT 许可，模型权重由各上游仓库提供并适用各自许可。
