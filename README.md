# Voice Maker · VoxCPM2 语音生成

`server.py` 提供常驻的本地语音服务，`generate.py` 单次合成 WAV，`extract.py` 从音视频制作声音模板并默认对参考短句组合降噪。TTS 默认依次探测 CUDA、Apple MPS、CPU，关闭模型编译，合成时不重复降噪。

## 选择模式

| 模式 | 适用场景 | 参考文件 |
| --- | --- | --- |
| `auto`（默认） | 同语种自动选 `ultimate`，跨语种或无法判断时选 `regular` | WAV，建议配同名 TXT |
| `regular` 普通克隆 | 优先保证目标语言的发音，例如日语参考生成普通话 | 只读 WAV，忽略 TXT |
| `ultimate` 极致克隆 | 同语种续写，尽量保留原音色、口音和节奏 | WAV 和同名 UTF-8 TXT，缺一会报错 |

**日语参考生成中文时，优先用默认模式或指定 `regular`。** 极致克隆可能把参考语言的发音习惯带到目标语言中，详见 [VoxCPM Issue #321](https://github.com/OpenBMB/VoxCPM/issues/321)。

## 准备环境

本机已有 Python 3.12 虚拟环境。以下命令用于 Windows CPU 环境。日常启动只需激活环境，不必重新安装。

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -m pip install uv
uv pip install --python python --torch-backend cpu -r requirements.txt
python -m pip check
```

在新电脑上先创建并激活独立的 Python 3.12 虚拟环境，进入项目目录，安装 uv 后按设备选择一条命令。切换 PyTorch 构建时建议使用新环境，避免沿用已安装的 CPU 包。

| 平台 | 安装命令 | 启动示例 |
| --- | --- | --- |
| Windows / Linux CPU | `uv pip install --torch-backend cpu -r requirements.txt` | `python server.py --device cpu` |
| NVIDIA，驱动支持 CUDA 12.8 时 | `uv pip install --torch-backend cu128 -r requirements.txt` | `python server.py --device cuda:0` |
| Apple Silicon，原生 arm64 Python | `uv pip install -r requirements.txt` | `python server.py --device mps` |

`--device auto` 按当前 PyTorch 的可用设备选择，无法判断剩余显存是否足够。手动指定不可用设备会报错。需要其他 CUDA 版本时选择与驱动及 PyTorch 2.11 匹配的构建。已在 Windows CPU 和 RTX 4060 Laptop 上验证合成，MPS 仅验证设备选择逻辑。

模型保存在 `pretrained_models/VoxCPM2`。缺少必要文件时脚本会从 ModelScope 下载约 5 GB 的权重，已有完整模型时直接从本地加载。

参考文件示例为 `references/suis/prompt.wav` 和 `references/suis/prompt.txt`。换声音时，选用有使用权的单人清晰录音，尽量去掉音乐和其他人的声音。TXT 中只写音频实际说出的原文，保留原语言，不要翻译或填入待生成的句子。

## 启动本地服务

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 -u server.py --device auto --port 9880 --threads 8 --cache-size 10 --max-jobs 8
```

等待 `Application startup complete`。服务仅监听 127.0.0.1，按 Ctrl+C 关闭。查看 [交互文档](http://127.0.0.1:9880/docs)。同一模型串行生成，等待请求按到达顺序调度。线程参数是 CPU 推理线程上限。队列上限包含运行中的请求，超出时 HTTP 返回 429。

CPU 默认启用深层特征缓存、部分 FP32 和 DiT 权重预转换。Windows 混合架构 CPU 可加 `--performance-cores` 让推理线程优先使用独立性能核。`server.py` 和 `generate.py` 均可用 `--no-dit-preconvert` 仅关闭预转换，或用 `--no-cpu-optimizations` 关闭全部 CPU 优化。CUDA 常驻服务仍默认启用 CUDA 图，可用 `--no-cuda-graphs` 关闭。详见[推理优化与状态检查](docs/inference.md)。

可选 `python server.py --device cuda:0 --warm-voice suis` 将常用声音的首次编码移到启动阶段。请替换为已有声音目录名。先缓存普通模式，有有效转写且缓存容量至少为 2 时再缓存极致模式。指定的模板不存在会导致启动失败。不指定时仍按需编码。

声音库以目录名为 ID。新增 `references/<名字>/prompt.wav` 后即可使用。首次请求按需编码，LRU 按模型实例、文件路径、音频修改时间、大小、文件编号和实际使用的转写区分特征。两种模式各占一项，默认最多 10 项。退出即释放，不保存合成音频或特征文件。手动替换同名同大小音频时不要保留原修改时间。

### HTTP 整句 WAV

另开 PowerShell 窗口执行。客户端决定是否保存返回的音频。

```powershell
$base = "http://127.0.0.1:9880"
Invoke-RestMethod "$base/v1/status"
Invoke-RestMethod "$base/v1/voices"
$json = @{voice="suis"; input="你好，欢迎回来。"; mode="auto"; steps=6} | ConvertTo-Json
Invoke-WebRequest "$base/v1/audio/speech" -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($json)) -OutFile "speech.wav"
```

`GET /v1/status` 可查看已选设备、可用设备、缓存命中次数和任务数量。可朗读文本为 1–500 字符，步数范围 1–50。不传 `voice` 时使用 `auto` 生成无参考语音。无效请求返回 422。

### 朗读边界

把正文和交付文件分开处理。建议助手端在生成时遵守下面的约定。

> 只把适合直接朗读的自然语言发送给语音服务。将代码、公式、表格和编码数据保存在合适的 Markdown、HTML 或其他文件中，用一句自然语言说明结果。不要把文件内容或原始路径发送给语音服务。

文件生成、保存和打开由上游应用负责。语音服务不会将拒绝的内容转成文件，也不会解码 Base64。generate.py、HTTP 和 /v1/speech 在选择克隆模式前检查整条输入。检测到代码、命令、编码串、数学表达式、链接或结构化标记时，整条输入都会替换为提示语，包括混合输入中的自然语言。仍使用请求指定的声音。增量对话按下文规则逐段检查。

| 入口 | 如何指定提示语种 | 如何识别拒读 |
| --- | --- | --- |
| 命令行 | `python -X utf8 generate.py "2+2=4" --language zh -o notice.wav` | 控制台显示未通过检查 |
| HTTP | `{"input":"2+2=4","language":"en","voice":"suis"}` | 成功合成时为 HTTP 200 WAV，响应头 `X-Voice-Gate: rejected` |
| WebSocket | `{"input":"2+2=4","language":"ja","voice":"suis"}` | `start` 帧增加 `"gate":"rejected"`，随后返回提示语音频 |

`language` 只控制拒读提示，不翻译正常正文。上述提示分别为“请使用自然语言。”、“Please use natural language.” 和“自然言語を使ってください。”。支持 [30 种提示语](voice_service/notices.py)，可用 `zh-CN`、`en-US` 等地区标签。默认 `auto` 从首个异常片段之前的自然语言推断，无可靠线索时使用中文。纯代码或纯编码没有目标语种，建议客户端明确传入会话语言。

门控采用本地规则，短编码与普通词、公式与日期可能有歧义，无法保证零漏判或零误判。客户端仍应先分离文件和正文。服务允许最多 16,384 字符进行检查，普通正文仍限 500 字符。空输入、超限或未知语种按无效请求处理，不合成提示。

### WebSocket 流式语音

连接 `ws://127.0.0.1:9880/v1/speech`，每条连接合成一个完整语句。先发送一个 JSON 文本帧。

```json
{"input":"你好，欢迎回来。","voice":"suis","mode":"auto","steps":6,"strategy":"auto","initial_ms":500}
```

1. 收到 `start` 后按其中的 `sample_rate` 设置播放器，二进制帧是单声道 PCM16 小端数据，无 WAV 头。
2. 依序播放音频，收到 `done` 时排空播放队列。收到 `error` 时读取 `message`。
3. 打断时先停止客户端播放并清空音频队列，再发送 `{"type":"cancel"}` 或断开连接。取消后服务不再发送后续音频，已开始的底层计算要到当前块结束才能释放。

| strategy | 开始发送的时机 |
| --- | --- |
| realtime | 首块生成后立即发送 |
| buffered | 累积到 initial_ms 毫秒或生成结束 |
| complete | 当前整句生成完成 |
| auto | 收到第三块时，用第二、三块的生成耗时除以对应音频时长估计 RTF。低于 0.8 立即发，0.8 到 1 之间预缓冲，达到 1 等整句生成完再发 |

首块可能包含参考编码与文本预填充，因此不计入稳态速度。整句或预缓冲积累的音频按最多 64 KiB 分包发送。以上策略也适用于增量对话的每个分段。在桌面客户端和 SDK 中，`auto` 还会[按设备选择整轮播放策略](docs/voice-client.md#整轮播放调度)。CPU 等待整轮音频就绪再开播，CUDA 和 MPS 保持流式播放。

## 实时对话和打断

可直接运行 `python desktop.py --auto-start --device auto`，详见[服务生命周期与 SDK 托管](docs/lifecycle.md)和[语音配置的保存与复用](docs/config.md)。也可按上文手动启动服务，另开一个终端运行桌面客户端。加 `--metrics` 可在每轮结束时查看[端到端性能报告](docs/metrics.md)。需要默认音频输出设备，Linux 播放端还需要 PortAudio。已有环境可运行 `python -m pip install "sounddevice>=0.5,<1"`。

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 desktop.py --voice suis --language zh
```

输入一段话并回车，随时输入新回复替换当前语音，参见[打断与上游取消](docs/voice-client.md#打断与上游取消)。输入 `/stop` 停止，`/quit` 退出。省略 `--voice suis` 可使用基础声音。只在内存中播放。上游程序也可以把一轮 UTF-8 增量文本写入 `python -X utf8 desktop.py --stdin --voice suis` 的标准输入，及时刷新输出，关闭管道表示本轮结束。

### 接入桌面助手

要直接连接大模型，可用 [chat.py 流式朗读回答](docs/chat.md)。新接入可使用 [VoiceClient SDK 与会话状态管理](docs/voice-client.md)，支持异步文本流、逐块写入和主动断句。原有 `Speaker` 用法仍然有效。请在同一个 asyncio 事件循环里复用一个 Speaker。多轮对话可用 `async with Speaker() as speaker:` 包住整个会话，进入时在后台线程初始化音频库，收到服务端采样率后再打开设备。交互命令行默认使用这一模式。正常排空后可复用同采样率的设备。用新回复替换旧回复时，只有成功中止旧流并清空队列后才会复用设备。单独打断正在播放的回复、中止失败、采样率变化或退出上下文时会关闭旧设备。

传入异步迭代器，每次产出新增加的文本，保留单词之间的空格。下一轮调用 play 会取消上一轮的发送、接收和播放，断开旧连接。

```python
import asyncio
from desktop import Speaker

async def deltas():
    yield "你好，"
    yield "欢迎回来。"
    await asyncio.sleep(1)  # 模拟等待模型继续输出
    yield "今天想做什么？"

async def main():
    async with Speaker() as speaker:
        # 在停止按钮或用户开始说话的事件回调中调用 speaker.interrupt()
        await speaker.play(deltas(), voice="suis", language="zh")

asyncio.run(main())
```

正常完成时任务会等待声卡排空。主动打断时任务收到 `asyncio.CancelledError`。流式播放时客户端最多缓存两秒 PCM，队列满时暂停取包，缺数据时填静音。CPU 的 `auto` 在内存中暂存整轮 PCM，收到 `done` 后连续播放。打断会丢弃队列，已经播放的声音无法撤回，底层推理在当前计算块结束后释放。麦克风活动检测和大模型调用由助手提供。

### 增量协议

每轮新建 `ws://127.0.0.1:9880/v1/dialogue` 连接。以下每行是独立的 JSON 文本帧。

```jsonl
{"type":"start","voice":"suis","language":"zh","strategy":"auto","mode":"auto","steps":6}
{"type":"delta","text":"你好，"}
{"type":"delta","text":"欢迎回来。下一句"}
{"type":"delta","text":"没有句号"}
{"type":"end"}
```

- 服务先发 `start` 声明采样率和 PCM 格式。每段先发 `segment` 和从 0 起的 `index`，随后发送二进制 PCM。全部发送完毕返回 `done`，失败返回 `error` 和 `message`。
- 中文句末标点和换行触发合成，长句优先按停顿切分，识别小数和常见英文缩写。最多每段 240 字符，每轮 16,384 字符，最多积压 128 段。超限返回错误。
- 没有句末标点时可用 `{"type":"flush"}` 提交当前片段并继续输入。`end` 提交尾句并停止收文。合成期间即使已发 end 也可发 `{"type":"cancel"}`，服务丢弃剩余任务并返回 `cancelled`。同时在本地停止播放。
- 门控检查拼好的每段。首次拒读的 `segment` 带 `"gate":"rejected"`，仅合成一次对应语言的提示语并结束本轮。之前的合法片段可能已播出。需要整条拒读时，请收齐文本后使用整句接口。

#### 增量首包和慢客户端

逐字或逐词输入时，可用 `speaker.play(deltas(), strategy="realtime", steps=6)` 或桌面参数 `--stdin --strategy realtime`。首段从收到首个有效字符起等待至少 200 ms 后，如果新一帧恰好结束在中文逗号或日文读点，且前面是 6 至 18 个汉字或假名，服务会提前合成一次。读点前需要有假名，以免拆开中文列举。200 ms 是判断条件，不会定时强制切句。一次送入的完整短句仍按原规则处理。

提前分句会减少模型可见的上下文。服务通常按 240 ms 的目标播放余量按需释放静音，尽量缩短接缝两侧的重复停顿。段内恢复发声时会补回暂存的停顿，但仍可能产生语气变化或较长停顿。若接缝任一侧整段近乎静音，服务在同一段内重试一次，再次静音则返回错误。已发出的静音可能增加实际开口延迟。优先考虑连贯性时使用默认的 `auto`。手动 `flush` 仍可指定分段。

`/v1/dialogue` 的 `realtime` 中文提前分句采用短停顿策略。指定中文，或语言为 `auto` 且首段为汉字加中文逗号时，前两段之间以 250 ms 为目标，第二段末尾尽量只留 220 ms 静音。不会拉伸语音或填长较短的停顿。按相邻包间隔加 60 ms 估算播放余量，目标限制在 180–240 ms。保留弱音或等待后续音频时可能多留静音。手动分段及指定日语时沿用原策略。

`realtime` 的首段会按 10 ms 窗口检查前导静音，默认保留起音前 80 ms 的保护区。只有被裁掉的额外 40 ms 接近静音且起音清晰时，才将保护区缩短到 40 ms。有相邻包时间时，按观测间隔向上取整到 10 ms，再预留 60 ms，首包目标限制在 140–260 ms。未测到间隔时目标为 160 ms。只利用已有静音，不额外等包，实际余量仍受推理波动影响。首包可能比未裁剪时晚到，比较体验时需同时测量输出设备开始出声的时间。Windows 默认 MME 输出与 WASAPI 默认端点同名时，桌面播放器优先尝试共享 WASAPI，打开失败时回退。

使用带转写的极致克隆时，提前分句的第二段可沿用第一段生成的声学特征，不把末尾整块静音加入续写上下文。仅限本轮同一模板，最多 48 个特征块。取消、重试、模板变更或后端不支持时独立生成。普通克隆不传递这些特征，避免把第一段意外产生的唱腔或口音带到后半句。模型仍可能在单段内跑调或漏读，建议对重要内容整句试听。

提前分句后，若第二段前 100 ms 有效语音的均方根音量比第一段高出约 4 dB 以上，播放器收到的后续音频会平滑衰减，最多降低约 3 dB。不会放大较轻的语音，也不改变音高。

提前分句可在模板旁配置 `seeds.json`，详见[本地试听种子和变速设置](docs/inference.md#本地试听种子)。

HTTP 客户端断开时，服务撤销排队或正在生成的请求。已启动的底层推理调用仍需自行返回。两个 WebSocket 接口每段最多排队 8 个发送包，每包最多 64 KiB。单次音频发送或入队阻塞超过 1 秒时，服务取消该段并尝试以 1013 关闭连接。客户端应持续接收数据，打断时丢弃本地剩余音频。

## 参考素材和共享工具

每个说话人使用独立的 `references/<名字>/` 目录，只保留以下三个文件。合成结果另存到 `outputs/<名字>-clone/`。

| 文件 | 用途 |
| --- | --- |
| `vocals.flac` | Demucs 分离的人声，方便重新选段。suis 的文件对应原片约 00:25 至 00:44 |
| `prompt.wav` | 从人声中选出的参考短句，当前 suis 模板为 16 kHz 单声道 |
| `prompt.txt` | 只转写 `prompt.wav` 中的短句，与同名 WAV 配对 |

本项目的 `reference_audio/` 从 AudioClone-Studio 提取了素材获取、分离、转写和选段功能，可独立运行，无需安装或定位原仓库。训练、乐谱和 GUI 模块均不参与。

本机的 FFmpeg 由所有使用 `py312` 的说话人共用。激活环境后可用 `Get-Command ffmpeg` 查看路径。程序通过硬链接复用 `imageio-ffmpeg` 的二进制文件，无需在每个说话人目录复制。仅在重建 Windows 虚拟环境且缺少 FFmpeg 时执行以下命令。

```powershell
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    python -m pip install imageio-ffmpeg
    $exe = python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
    New-Item -ItemType HardLink -Path "$env:VIRTUAL_ENV\Scripts\ffmpeg.exe" -Target $exe
}
ffmpeg -version
```

## 提取新模板

默认在选段后对 `prompt.wav` 应用 D 版组合降噪，`--skip-denoise` 可关闭。已有模板可用 `python extract.py references/suis --from-template --speaker suis_clean` 另存副本。自动检测和复现原 D 版所用的手选区间见[参考音频降噪](docs/inference.md#参考音频降噪)。

使用有权处理的单人说话素材。下面的命令选取原电台第 25–44 秒，创建新模板 `references/suis_demo/`，不会覆盖已有的 `references/suis/`。

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 -u extract.py "https://www.bilibili.com/video/BV1o29eB4EAH/" `
  --speaker suis_demo --language ja --start 25 --end 44
```

也可以将第一个参数换成本地视频或音频路径，或使用 yt-dlp 支持的链接。B 站主接口返回 HTTP 412 时会尝试从分 P 列表获取 CID。已有干净人声时可跳过分离，例如从本机的 FLAC 重新选段。

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 -u extract.py "references/suis/vocals.flac" `
  --speaker suis_recut --language ja --skip-separation
```

- `--speaker` 必填，使用新目录名。目标目录已存在时停止，避免覆盖校对好的模板。
- `--start`、`--end` 是相对原素材起点的秒数，默认处理全长。URL 可能需要先下载完整音轨。长视频建议先圈定独白范围，节省 CPU 时间。
- `--language` 指原音频语言，默认 `auto`。知道语种时建议明确指定，如 `ja`、`zh`、`en`。
- `--separator-device` 控制 Demucs，`--asr-device` 控制 faster-whisper，各自默认 `cpu`，可指定 `cuda` 或 `cuda:N`。Whisper 依赖 CTranslate2 的 CUDA 运行库，独立于 PyTorch。Mac 上这两个阶段保留 CPU。首次运行可能需要联网下载模型，后续共用模型缓存。`--asr-model` 默认 `small`，也可传入本地模型目录。
- `--min-confidence` 默认 0.5，取值 0–1。按平均词置信度过滤，允许 3–12 秒，优先选择 4–8 秒、停顿处切分的片段。脚本不区分多人身份，使用前请试听并校对 `prompt.txt`。
- 下载、分离和转写的中间文件在任务结束时自动清理。通过筛选后仅保存三份文件，`vocals.flac` 对应所选时间范围。

校对后即可合成。例如在上述 PowerShell 环境运行：

```powershell
python -X utf8 -u generate.py "大家好，欢迎收听今天的节目。" `
  --prompt "references/suis_demo/prompt.wav" -o "outputs/suis_demo-clone/demo.wav"
```

## 三种合成模式的完整执行命令

每段都可以在新的 PowerShell 窗口中单独执行。示例使用不同的输出文件，重复执行同一段会覆盖对应 WAV。

### 自动选择 · auto

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 -u generate.py "大家好，这里是今天的电台时间。" `
  --mode auto `
  --prompt "references/suis/prompt.wav" `
  --steps 6 `
  -o "outputs/suis-clone/auto_zh.wav"
```

可省略 `--mode auto`。配合本项目的日语转写，以上中文应显示 `auto → regular`。把正文换成 `みなさん、こんにちは。` 时应显示 `auto → ultimate`。

### 普通克隆 · regular

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 -u generate.py "(标准普通话，语气自然)大家好，欢迎收听今天的节目。" `
  --mode regular `
  --prompt "references/suis/prompt.wav" `
  --steps 10 `
  -o "outputs/suis-clone/regular_zh.wav"
```

只传入 `reference_wav_path`。可以在句首用括号描述语气、语速或发音。

### 极致克隆 · ultimate

```powershell
Set-Location 'D:\Code-Programmes\voice-maker'
& "$HOME\.venvs\py312\Scripts\Activate.ps1"
python -X utf8 -u generate.py "みなさん、こんにちは。" `
  --mode ultimate `
  --prompt "references/suis/prompt.wav" `
  --steps 6 `
  -o "outputs/suis-clone/ultimate_ja.wav"
```

脚本将同一段 WAV 同时传给 `reference_wav_path` 和 `prompt_wav_path`，并把同名 TXT 作为 `prompt_text`。如果开头带出上一句的尾音，可换用收尾更清晰的参考片段。

## 自动判断和参数说明

- `auto` 使用 Lingua 在本地识别转写文本和目标正文的语言，不会对录音做语音识别。识别前忽略开头的中英文括号指令，合成时仍保留指令。
- TXT 缺失、为空、无法按 UTF-8 读取，或识别器无法确定语言时，自动使用普通克隆。短句、纯汉字日文、混合语言和专有名词有可能误判，遇到这种情况请手动选模式。
- 不传 `--prompt` 且使用默认模式时，只根据文本合成语音。手动选择 `regular` 或 `ultimate` 时必须提供参考音频。
- `--steps` 为正整数，默认 6。CPU 上先用 6 步试听，再按需尝试 10 步。步数越多通常越慢。
- `-o` 或 `--output` 指定 WAV 路径，默认是当前目录的 `demo.wav`。脚本会创建父目录。
- 使用 `python -X utf8 generate.py --help` 查看参数。PowerShell 的续行反引号后不能有空格。

## 开发与验证

可运行 `python soak.py --cycles 100` 做[多轮对话和长时间运行验证](docs/soak.md)。涉及启动或播放时另见[桌面实机检查](docs/soak.md#桌面实机检查)。按 [AGENTS.md](AGENTS.md) 新增对应的单元测试。安装时将 `requirements.txt` 换成 `requirements-dev.txt`，确保 FFmpeg 可用，在项目根目录运行 `python -m pytest -q` 和 `python -m pip check`。测试含每个 Python 文件不超过 300 行的检查。GitHub 工作流在推送及拉取请求时运行全套测试。模型文件和用户素材不进入测试仓库。
