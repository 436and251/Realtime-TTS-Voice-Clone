# 本地推理优化与试听

[返回使用指南](../README.md)

## 参考音频降噪

`extract.py` 先分离、转写和选择短句，再对选出的 16 kHz 单声道音频做一次 D 版组合降噪。先用四阶 70 Hz 高通滤波去掉直流偏移和低频干扰，再按低音量区间估计噪声频谱，平滑衰减接近噪声的成分。保留采样点数，不对生成语音做后处理。已有环境请补装 `python -m pip install "scipy>=1.11"`。

- 默认自动选取至少 120 毫秒的低音量区间。没有可靠停顿时只做高通，避免把连续发音当成噪声。
- `--skip-separation` 跳过 Demucs，仍然会处理参考短句。新素材可加 `--skip-denoise` 保留选段原音。降噪可能改变克隆的语气和发音，请对照试听开头、数字和尾音。
- `--from-template` 直接读取已有模板目录里的 `prompt.wav`，另存到新的说话人目录。原样复制已有的 `prompt.txt` 和 `vocals.flac`，不重新转写，不沿用旧种子表。请始终从未降噪的模板开始，避免重复处理。

下面的手动区间只用于复现本机原始 5.15 秒 `suis` 模板的 D 版。其他录音请省略全部 `--noise-window`，或按新录音的低音量片段重新选择。起止秒数相对 `prompt.wav` 开头，按时间排列，不重叠。

```powershell
python -X utf8 extract.py references/suis --speaker suis_d --from-template `
  --noise-window 0.032 0.090 --noise-window 0.720 0.930 `
  --noise-window 2.615 2.680 --noise-window 3.050 3.200
```

若 `suis_d` 已存在，直接使用 `python desktop.py --voice suis_d --language zh` 连接本地服务。单次合成传入 `--prompt references/suis_d/prompt.wav`。模板只存放在本机。

## CPU 特征缓存与部分 FP32

服务和单次生成在实际设备为 CPU 时默认启用。自动选择 CUDA 或 MPS 时跳过。以下命令在项目根目录运行，第二条用于对照原始 CPU 路径。

```powershell
python server.py --device cpu --threads 8
python server.py --device cpu --threads 8 --no-cpu-optimizations
```

单次生成可用 `python generate.py "你好。" --device cpu --no-cpu-optimizations` 关闭。推理步数、采样率和线程默认值不变。新旧计算顺序不同，固定种子也可能产生不同的音高、停顿或语气。已审核的声音种子建议重新试听。

- 首次预填充用原始精度计算音频特征，并保存紧凑副本。复用时要求输入张量的形状、步幅和内容完全相同。不同文本可能命中相同的音频特征；同一个声音也可能因为文本长度或续写上下文变化而未命中。
- 每个模型最多缓存 16 项，单项输入与输出数据合计上限 1 MiB，超过上限不缓存。按最近使用顺序淘汰，退出进程即释放。没有新增磁盘文件。单次生成不能跨进程复用缓存。
- 预填充特征编码以外的多行 BF16 线性运算临时转为 FP32，结果转回 BF16。单行计算沿用原实现。切换精度可能增加临时内存需求，实际速度取决于处理器和负载。FP32 运算失败时该模型停用转换并用原算子重试。
- `GET /v1/status` 返回 `cpu_optimizations`（优化已加载）、`cpu_fp32`（部分 FP32 仍生效）、`feature_cache`（深层特征的命中、未命中、当前数量和容量）。原有 `cache` 记录参考模板编码，`--warm-voice` 只预热这一层。首包实测应区分两层缓存和播放缓冲。

## CPU DiT 权重与性能核

`server.py` 和 `generate.py` 共用以下选项，仅在最终设备为 CPU 时生效。已安装旧版依赖的环境需要补充 `python -m pip install "psutil>=5.9"`。

| 选项 | 行为 |
| --- | --- |
| 默认 | 加载模型时将 DiT 的 BF16 线性层权重预转换为 FP32，线程仍由系统调度 |
| `--performance-cores` | 尝试把推理线程和 PyTorch OpenMP 工作线程限制到性能核，每个物理核心开放一个逻辑处理器 |
| `--no-dit-preconvert` | 保留按需 FP32 转换，节省常驻内存，可与性能核选项组合 |
| `--no-cpu-optimizations` | 关闭以上优化、部分 FP32 和深层特征缓存，优先于其他选项 |

在本机 i7-14700 上使用 8 个性能核时，可分别执行以下命令启动服务或单独合成。

```powershell
python server.py --device auto --threads 8 --performance-cores
python generate.py "你好，欢迎回来。" --device cpu --performance-cores --prompt references/suis/prompt.wav -o demo.wav
```

当前 VoxCPM2 的 91 个 DiT 线性层预转换后，权重常驻内存约增加 404 MiB。加载时先准备完整 FP32 副本，再替换模型实例中的权重，不修改磁盘文件。若可用内存不足以容纳副本并预留 1 GiB，或准备失败，沿用动态转换。单行计算仍使用原精度。

性能核调度仅适用于 x64 Windows、单处理器组、存在不同效率等级且 PyTorch 加载了兼容 Intel OpenMP 运行库的环境。通过该运行库的内部接口枚举推理线程，升级 PyTorch 后需复测。可用性能核少于实际推理线程数、现有线程限制不兼容或拓扑不可识别时，保留系统调度。不会自动减少线程数，也不更改整个进程的亲和性。退出时恢复原线程范围。若系统本来就在性能核上调度，额外收益可能很小。

查看 `GET /v1/status` 的 `dit_preconverted_layers` 和 `performance_cpus`。前者为预转换层数，0 表示未预转换。后者为选中的逻辑处理器编号，空数组表示未应用性能核限制。CUDA 和 MPS 分别显示 0 和空数组。

## CUDA 图

常驻 CUDA 服务默认在启动时合并语音编解码器的固定权重归一化计算，预热 6 步流式推理并捕获固定形状的 CUDA 图。当步数为 6、CFG 为 2 且启用 CFG-Zero* 时，额外尝试捕获完整的欧拉求解过程，每次仍独立采样噪声。文本预填充和有状态音频解码仍由原模型执行。形状不匹配时走原计算。核心图捕获失败或预热输出不一致时放弃整组图，额外求解图失败时沿用核心图。用 `GET /v1/status` 的 `cuda_graphs` 确认是否启用。显存紧张或需要对照测试时传 `--no-cuda-graphs` 关闭上述启动优化。单次生成、CPU 和 MPS 不启用这些优化。

## 本地试听种子

在声音模板目录的 `prompt.wav` 旁可放置 `seeds.json`。文件仅保存在本机。下面是格式示例，种子数值仅作示范。

```json
[
  {
    "language": "zh", "mode": "regular", "steps": 6,
    "approved": {"今天的天气真好，": 123},
    "tempo": {"123": 0.92},
    "candidates": {"如果你有时间，": 456},
    "rejected": [789]
  }
]
```

仅 CPU 和 CUDA 的实时对话提前分句读取此表。按模板目录、实际克隆模式、步数、语言和首段完整文本（含标点）匹配。自动语言仅使用唯一匹配项。试听确认后将对应条目从 `candidates` 移入 `approved`，下次请求生效。`rejected` 优先于批准项。无匹配、配置损坏、重复配置或重试时沿用正常随机推理。替换参考音频或转写时应重新审核并移走旧表。

`tempo` 可选，按种子编号字符串设置 0.90 到 1.00 的播放速度。省略或数值无效时使用原速。只有命中批准表的提前分句才对两段使用同一速度。服务通过 PyAV 在进程内用 FFmpeg 的 `atempo` 滤镜保调放慢，整包近静音直接放行，句末排空滤镜，取消时丢弃余音。首包尽量多留 50 ms 已有静音补偿滤镜缓冲。变速后首次输出不足 180 ms 时会等待后续包或本段结束，可能增加首包延迟。实际整句时长还受停顿和播放余量影响。

第二段沿用第一段结束时的随机状态，跨请求独立保存，模板特征改变时停止沿用。不同后文、模型版本和设备仍可能改变结果。固定种子不能保证其他句子没有唱腔或口音变化。
