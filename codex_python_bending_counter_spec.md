# Python 项目构建规格：基于音频 + 视频融合的弯折次数统计

> 这个文档是给 Codex / 代码生成器的构建说明。目标是生成一个**可运行、可调参、可输出调试结果**的 Python 工程，用来从 `mp4` 视频中统计机械弯折次数。
>
> 当前任务不是做通用动作识别，而是做一个**工程型计数器**：
> - 计数对象：**到达最大行程的一次弯折事件**
> - 不要把一次弯折内部的很多高频振动小峰值误当成很多次弯折
> - 需要有**安全冗余**：当音频严重受噪声干扰时，系统仍然可以依赖视频通道进行确认；当视频被手遮挡时，系统要能识别“当前视频不可靠”而不是胡乱计数

---

## 1. 项目目标

构建一个 Python 项目，输入一段带音频的机械弯折视频，输出：

1. 最终弯折次数 `final_count`
2. 每次事件的时间戳 `event_timestamps`
3. 每次事件的置信度 `confidence`
4. 调试图与调试视频，便于人工核查
5. 异常日志，比如：
   - 音频削顶
   - 视频跟踪丢失
   - 音视频不同步
   - 事件只被单通道触发

**核心定义：**
一次弯折不等于音频里一个局部峰值，而等于**一次“最大行程事件”**。同一次弯折在时域上可能出现很多细碎峰值，这些峰值多数属于同一事件内部的振铃，不应重复计数。

这个定义与声发射分析里“hit / event”和“ringing count”的区分是一致的：一个 hit 内部可以有多个 threshold crossing，但 hit 只算一个事件。参考：Du 等关于声发射参数的综述性说明。  
链接：<https://www.sciencedirect.com/science/article/abs/pii/S1365160919309293>

---

## 2. 当前视频的先验信息（按当前样例默认）

请先按下面假设实现，后续参数都放到配置文件中：

- 输入视频示例：`4.mp4`
- 视频分辨率：`1280 x 720`
- 视频帧率：`30 fps`
- 视频时长：约 `32.63 s`
- 音频采样率：`44.1 kHz`
- 音频通道：`mono`
- 机械主体基本固定，主要运动件在画面中部
- 操作者的手套会间歇性遮挡局部区域
- 运动方向以**单一主方向**为主（默认按竖直方向处理，但代码应允许切换为水平）

---

## 3. 技术路线总览

采用**混合决策级融合**，不要直接把音频原始波形和视频像素强行拼接到一个模型里。理由：

- 音频采样率很高，视频只有 30 帧每秒
- 两路信号时间分辨率差异大
- 任务本身是工程计数，不需要一开始就上深度学习
- 先用可解释的经典方法更容易排错、调参和做安全冗余

推荐结构：

1. **音频通道**：发现候选事件（candidate event）
2. **视频通道**：确认是否真的到达最大行程（max-stroke confirmation）
3. **融合状态机**：只有满足计数条件才加 `1`
4. **健康度评估**：判断当前音频通道或视频通道是否失效
5. **降级策略**：一条通道异常时，另一条通道可降级工作，但必须打低置信度标签

多模态融合层级可以参考音视频融合综述，尤其是 feature-level / decision-level / hybrid fusion 的讨论。  
链接：<https://www.cambridge.org/core/services/aop-cambridge-core/content/view/5BA206CFFEC3BAE321842B8EB820E179/S2048770314000110a.pdf/div-class-title-survey-on-audiovisual-emotion-recognition-databases-features-and-data-fusion-strategies-div.pdf>

---

## 4. Python 工程要求

请 Codex 生成一个**标准工程化目录**，不要只写一个超长脚本。

建议目录：

```text
bend_counter/
├─ pyproject.toml
├─ README.md
├─ requirements.txt
├─ configs/
│  └─ default.yaml
├─ data/
│  └─ 4.mp4
├─ src/
│  └─ bend_counter/
│     ├─ __init__.py
│     ├─ cli.py
│     ├─ io_utils.py
│     ├─ audio_processing.py
│     ├─ video_tracking.py
│     ├─ synchronization.py
│     ├─ fusion.py
│     ├─ health_monitor.py
│     ├─ visualization.py
│     ├─ reporting.py
│     └─ types.py
├─ tests/
│  ├─ test_audio_processing.py
│  ├─ test_video_tracking.py
│  ├─ test_fusion.py
│  └─ test_health_monitor.py
└─ outputs/
   └─ (运行后自动生成)
```

### 4.1 推荐依赖

尽量使用这些 Python 库：

- `numpy`
- `scipy`
- `opencv-python`
- `matplotlib`
- `pandas`
- `pyyaml`
- `tqdm`
- `soundfile`
- `ffmpeg-python` 或通过 `subprocess` 调系统 `ffmpeg`
- `pytest`

说明：

- 音频建议先从视频中提取成 `wav`，再做分析
- 不要求深度学习框架；第一版**不要依赖 PyTorch**
- 代码必须包含类型注解和必要注释
- 所有阈值都应可配置，不要写死在函数内部

---

## 5. 音频通道设计

### 5.1 音频目标

音频通道的任务不是“数所有峰值”，而是：

- 先把一次弯折内部的高频振铃压成一个更稳定的事件包络
- 再输出候选事件时间段
- 再交给融合模块决定要不要真的计数

### 5.2 处理流程

请实现以下处理链：

1. 从视频中提取单声道音频
2. 归一化到 `[-1, 1]`
3. 带通滤波（默认先试 `300–3000 Hz`，参数可配）
4. 计算 Hilbert 包络
5. 对包络做移动平均或中值平滑
6. 使用滑动中位数 + MAD 估计噪声底
7. 用双阈值状态机提取事件段
8. 将很近的碎段合并，避免把一次振铃拆成多个事件
9. 再用物理最小周期 `min_cycle_gap_ms` 去重

### 5.3 核心公式

#### 5.3.1 Hilbert 包络

对带通后的音频信号 \(x_f(t)\)，先构造解析信号：

\[
z(t)=x_f(t)+j\mathcal{H}\{x_f(t)\}
\]

其包络定义为：

\[
e(t)=|z(t)|
\]

这里 \(\mathcal{H}\{\cdot\}\) 表示 Hilbert 变换。对你的任务来说，包络的作用是把“一团快速振荡”压缩成一个更平滑的能量包，便于把同一次弯折视为一个事件。

可以在实现中同时提供短时能量作为可选方案：

\[
E[n]=\sum_{m=0}^{L-1} x^2[n-m]w[m]
\]

其中 \(w[m]\) 是短时窗。

关于端点检测和双阈值思想，可参考 endpoint detection 综述。  
链接：<https://www.sciencedirect.com/science/article/abs/pii/S0003682X19309521>

#### 5.3.2 自适应阈值

设包络为 \(e[n]\)，滑动基线为 \(b[n]\)，稳健尺度估计为 \(\sigma[n]\)：

\[
b[n] = \mathrm{movmedian}(e[n])
\]

\[
\sigma[n] = 1.4826 \cdot \mathrm{movmedian}(|e[n]-b[n]|)
\]

高阈值和低阈值：

\[
T_{hi}[n] = b[n] + k_h\sigma[n]
\]

\[
T_{lo}[n] = b[n] + k_l\sigma[n], \quad k_h > k_l
\]

其中：

- 当 \(e[n] \ge T_{hi}[n]\) 时进入事件
- 当 \(e[n] \le T_{lo}[n]\) 时退出事件

双阈值的作用是避免在同一个事件内部由于抖动而重复开关。

### 5.4 音频输出

请输出：

- `audio_envelope`
- `audio_threshold_hi`
- `audio_threshold_lo`
- `audio_candidate_segments`
- `audio_candidate_peaks`
- `audio_health_score`
- `audio_anomalies`

### 5.5 音频健康度与异常检测

请至少实现以下检查：

1. **削顶检测**：大量样本接近 `|x|=1`
2. **持续高噪声**：包络长时间不回落
3. **异常事件率**：单位时间候选事件数量超过机械上限
4. **目标频带能量占比过低**：说明主要能量不是来自目标机械声

输出一个 `audio_health_score in [0,1]`。

---

## 6. 视频通道设计

### 6.1 视频目标

视频通道的任务是提取一个**位移时间序列** \(s_v(t)\)，再根据位移与速度判断是否到达最大行程。

**注意：**
不要直接对每一帧做复杂检测模型。优先实现稳定、可解释、可调试的传统视觉跟踪。

### 6.2 当前视频的推荐 ROI 原则

当前视频里，建议默认关注：

- 画面中部真正参与弯折的金属运动件
- 竖直铜杆附近的滑块 / 冲头 / 接触区域

请避免把以下区域纳入模板：

- 手套和手指
- 大面积绿色机身背景
- 高反光、亮度闪烁特别强的区域
- 经常被遮挡的边缘区域

第一版请实现：

1. **手工框选 ROI**（默认）
2. 将 ROI 保存到配置文件或单独的 `roi.json`
3. 后续再次运行时直接复用 ROI

### 6.3 默认跟踪算法：模板匹配

请首先实现 `cv2.matchTemplate` 的局部搜索版本。

归一化互相关形式：

\[
\gamma_t(u,v)=
\frac{
\sum_{x,y}(T(x,y)-\bar T)(I_t(x+u,y+v)-\bar I_{t,u,v})
}{
\sqrt{\sum_{x,y}(T(x,y)-\bar T)^2}
\sqrt{\sum_{x,y}(I_t(x+u,y+v)-\bar I_{t,u,v})^2}
}
\]

然后取：

\[
(u_t,v_t)=\arg\max_{u,v}\gamma_t(u,v)
\]

如果机械主运动方向是竖直方向，则可令：

\[
s_v(t) = v_t
\]

如果主运动方向是水平方向，则切换为 \(u_t\)。

模板匹配和归一化互相关可参考 Lewis 的经典文章。  
链接：<https://scribblethink.org/Work/nvisionInterface/nip.pdf>

### 6.4 备用跟踪算法：Lucas–Kanade 光流

当模板匹配置信度低时，允许自动切换到 Lucas–Kanade 金字塔光流，对 ROI 中的角点进行跟踪，再将多个角点位移做中值融合，得到更稳的 \(s_v(t)\)。

Lucas–Kanade / image alignment 的统一框架可参考 Baker 与 Matthews。  
链接：<https://www.ri.cmu.edu/pub_files/pub3/baker_simon_2004_1/baker_simon_2004_1.pdf>

### 6.5 视频位移后处理

请实现：

1. 中值滤波或 Savitzky–Golay 平滑
2. 计算速度

\[
\dot s_v(t) \approx \frac{s_v(t)-s_v(t-\Delta t)}{\Delta t}
\]

3. 根据分位数自动估计量程：

- `s_low = quantile(s_v, 0.05)`
- `s_high = quantile(s_v, 0.95)`
- `T_reset = s_low + 0.30 * (s_high - s_low)`
- `T_arm   = s_low + 0.70 * (s_high - s_low)`
- `T_max   = s_low + 0.90 * (s_high - s_low)`

### 6.6 视频“到达最大行程”的判定

建议定义为：

\[
s_v(t) > T_{max}
\]

且满足速度由正变为零或负：

\[
\dot s_v(t-\Delta t) > 0, \quad \dot s_v(t) \le 0
\]

意思是：位移已经接近顶部，同时运动趋势发生翻转，说明已经触顶或到达最大行程。

### 6.7 视频输出

请输出：

- `video_displacement`
- `video_velocity`
- `video_match_score`
- `video_maxstroke_candidates`
- `video_health_score`
- `video_anomalies`

### 6.8 视频健康度与异常检测

请至少实现：

1. 模板匹配最大相关值过低
2. 跟踪点丢失率过高
3. 短时间位移跳变过大（明显不符合机械运动连续性）
4. ROI 被手严重遮挡
5. 画面模糊程度异常上升

输出 `video_health_score in [0,1]`。

---

## 7. 音视频同步

### 7.1 目标

音频和视频采样率不同，不要强行逐样本对齐。请实现两种同步方式：

1. **手动指定延迟** `lag_ms`
2. **自动估计延迟** `lag_ms = auto`

### 7.2 自动估计建议

请把音频包络重采样到视频时间轴，或者把视频位移上采样到统一时间轴，然后做互相关估计延迟：

\[
\tau^* = \arg\max_{\tau} \sum_t a(t)\,v(t+\tau)
\]

其中：

- \(a(t)\)：音频包络或音频候选事件序列
- \(v(t)\)：视频位移导数绝对值、或视频到顶事件脉冲序列

输出：

- `estimated_lag_ms`
- `sync_confidence`

如果自动同步置信度太低，请允许用户在配置文件中手动覆盖。

---

## 8. 融合策略

### 8.1 不要直接做原始特征拼接分类

第一版不要上神经网络，也不要直接把波形和像素喂给黑盒分类器。第一版请实现**事件级 + 状态机融合**。

### 8.2 融合原则

推荐采用：

- **音频负责触发候选**
- **视频负责确认到达最大行程**
- **最终由状态机决定是否加 1**

### 8.3 事件匹配窗口

对每个音频候选时刻 \(t_a^i\)，在视频时间轴中寻找：

\[
[t_a^i + \tau - \Delta,\; t_a^i + \tau + \Delta]
\]

其中：

- \(\tau\)：音视频延迟
- \(\Delta\)：匹配容忍窗口，默认 `100 ms`

若窗口内存在“视频最大行程事件”，则认为音视频匹配成功。

### 8.4 状态机设计

请实现一个明确的有限状态机：

- `READY`
- `ARMED`
- `COUNTED`

#### 状态转移建议

1. `READY -> ARMED`
   - 音频候选出现，或
   - 视频位移进入接近最大行程区域 `s_v > T_arm`

2. `ARMED -> COUNTED`
   - 视频确认达到最大行程，且
   - 在匹配窗口内存在音频候选
   - 然后 `count += 1`

3. `COUNTED -> READY`
   - 只有当位移回落到 `s_v < T_reset` 时才允许复位

这样设计的目的，是防止在顶端抖动时重复计数。

### 8.5 融合置信度

请输出每个事件的融合置信度：

\[
P_f = w_a P_a + w_v P_v
\]

其中：

\[
w_a = \frac{r_a}{r_a + r_v}, \qquad
w_v = \frac{r_v}{r_a + r_v}
\]

- \(P_a\)：音频事件置信度
- \(P_v\)：视频事件置信度
- \(r_a\)：音频健康度
- \(r_v\)：视频健康度

如果某一通道健康度极低，则其权重要自动下降。

---

## 9. 安全冗余与降级策略

这是工程里最重要的一部分之一。请务必实现。

### 9.1 正常模式

当以下条件同时满足时：

- 音频健康
- 视频健康
- 音视频事件能对齐

则输出：

- `counted = True`
- `confidence = high`
- 计入正式总数 `final_count`

### 9.2 降级模式 A：视频正常，音频异常

例如出现大噪声、碰撞外声、说话声、音频削顶等。此时：

- 如果视频能够稳定确认最大行程，可允许 `video_only_count`
- 但必须标记：
  - `mode = video_only`
  - `confidence = low or medium`
  - 默认**不进入正式总数**，除非配置中显式允许

### 9.3 降级模式 B：音频正常，视频异常

例如手遮挡、ROI 丢失、模板相关值长期低。此时：

- 允许记录 `audio_only_candidate`
- 作为候选事件写入日志
- 默认**不直接进入正式总数**，除非配置显式允许

### 9.4 不确定模式

当下面任一情况发生时：

- 两个通道都不健康
- 两个通道长期严重冲突
- 自动同步失败且无人工校准

输出：

- `counted = False`
- `confidence = very_low`
- `reason = uncertain`

并在报告里高亮提醒人工复核。

---

## 10. 可视化与输出文件

每次运行后，请生成一个独立输出目录，例如：

```text
outputs/run_2025xxxx_xxxxxx/
```

目录中至少包含：

1. `summary.json`
2. `events.csv`
3. `audio_envelope.png`
4. `video_displacement.png`
5. `fusion_timeline.png`
6. `debug_overlay.mp4`
7. `anomalies.json`
8. `config_used.yaml`

### 10.1 `summary.json` 示例字段

```json
{
  "video_path": "data/4.mp4",
  "final_count": 0,
  "official_count": 0,
  "video_only_count": 0,
  "audio_only_candidates": 0,
  "estimated_lag_ms": 0.0,
  "sync_confidence": 0.0,
  "audio_health_mean": 0.0,
  "video_health_mean": 0.0,
  "notes": []
}
```

### 10.2 `events.csv` 示例字段

```text
event_id,t_audio_s,t_video_s,t_fused_s,mode,counted,confidence,audio_score,video_score,audio_health,video_health,reason
```

### 10.3 调试视频要求

请在 `debug_overlay.mp4` 上叠加：

- 当前帧编号
- 当前位移值 `s_v`
- 当前状态机状态
- 当前视频匹配分数
- 当前是否检测到音频候选
- 当前总计数
- 当前 ROI 框

如果某帧 `video_health_score` 很低，请用明显文字标出：`VIDEO UNRELIABLE`。

---

## 11. CLI 接口要求

请实现一个命令行入口，例如：

```bash
python -m bend_counter.cli \
  --video data/4.mp4 \
  --config configs/default.yaml \
  --output outputs/run_demo
```

还需要支持：

```bash
python -m bend_counter.cli --video data/4.mp4 --select-roi
```

功能要求：

- `--select-roi`：弹出窗口手动选 ROI，并保存到配置
- `--override-lag-ms`：手动覆盖自动同步结果
- `--tracker template|lk`
- `--save-debug-video`
- `--save-plots`
- `--allow-video-only-official`
- `--allow-audio-only-official`

---

## 12. 配置文件要求

请提供 `configs/default.yaml`，建议内容如下：

```yaml
audio:
  target_sr: 16000
  bandpass_low_hz: 300
  bandpass_high_hz: 3000
  envelope_smooth_ms: 20
  baseline_window_s: 1.0
  high_k: 4.0
  low_k: 2.0
  merge_gap_ms: 80
  min_event_ms: 10
  max_event_ms: 400
  min_cycle_gap_ms: 350
  clipping_abs_threshold: 0.98
  max_event_rate_hz: 5.0

video:
  motion_axis: y
  tracker: template
  roi: null
  search_margin_px: 40
  smooth_frames: 5
  reset_quantile: 0.30
  arm_quantile: 0.70
  max_quantile: 0.90
  match_score_min: 0.55
  max_jump_px: 20
  blur_threshold: 50.0

sync:
  mode: auto
  lag_ms: 0.0
  search_range_ms: 500
  match_window_ms: 100

fusion:
  require_audio_and_video: true
  allow_video_only_official: false
  allow_audio_only_official: false

health:
  audio_health_min: 0.4
  video_health_min: 0.4

output:
  save_debug_video: true
  save_plots: true
```

---

## 13. 代码实现细节要求

### 13.1 `audio_processing.py`

请至少实现：

- `extract_audio_from_video(video_path, wav_path, sr)`
- `load_audio(wav_path)`
- `bandpass_filter(x, sr, low_hz, high_hz)`
- `compute_hilbert_envelope(x)`
- `compute_adaptive_thresholds(env, window_s, high_k, low_k)`
- `detect_audio_segments(env, thi, tlo)`
- `merge_segments(segments, merge_gap_samples)`
- `pick_audio_event_peaks(env, segments, min_cycle_gap_samples)`
- `estimate_audio_health(...)`

### 13.2 `video_tracking.py`

请至少实现：

- `select_roi(frame)`
- `track_template(video_path, roi, motion_axis, search_margin_px)`
- `track_lk(video_path, roi, motion_axis)`
- `smooth_displacement(s)`
- `compute_velocity(s, t)`
- `detect_video_maxstroke_events(s, v, thresholds)`
- `estimate_video_health(...)`

### 13.3 `synchronization.py`

请至少实现：

- `resample_audio_feature_to_video_time(...)`
- `estimate_lag_cross_correlation(...)`
- `apply_lag_to_audio_events(...)`

### 13.4 `fusion.py`

请至少实现：

- `run_fusion_state_machine(...)`
- `match_audio_video_events(...)`
- `compute_event_confidence(...)`
- `summarize_counts(...)`

### 13.5 `visualization.py`

请至少实现：

- 音频包络图
- 视频位移图
- 融合时间线图
- 调试视频叠加

---

## 14. 测试要求

请给出基本 `pytest` 单元测试。

至少验证：

1. 音频里一个长事件包内含很多局部峰值时，只产生 **1 个候选事件**
2. 两个事件间隔小于 `merge_gap_ms` 时被合并
3. 两个候选峰间隔小于 `min_cycle_gap_ms` 时不重复计数
4. 视频位移到顶后反复抖动时，状态机只计 **1 次**
5. 视频跟踪分数很低时，`video_health_score` 明显下降
6. 音视频延迟改变时，自动同步能给出合理估计

最好额外构造一个最小可重复样本：

- 人工合成一段带高频振铃的音频
- 人工合成一个单峰位移序列
- 用它来验证融合逻辑

---

## 15. 当前项目的实施优先级

请按下面顺序实现，不要一上来把所有高级功能混在一起：

### Phase 1：最小可用版本（必须完成）

- 音频提取
- 音频包络 + 自适应双阈值候选事件
- 手工 ROI 选择
- 模板匹配提取视频位移
- 视频到顶检测
- 状态机融合
- 结果图和 `summary.json`

### Phase 2：增强稳定性（建议完成）

- 自动音视频同步
- 视频健康度
- 音频健康度
- `video_only` 和 `audio_only` 降级模式
- 调试视频输出

### Phase 3：更强鲁棒性（可选）

- Lucas–Kanade 备用跟踪器
- ROI 自动重初始化
- 遮挡检测
- 更完整的报告模块

---

## 16. 对 Codex 的明确实现要求

请严格遵守以下要求：

1. **不要把计数定义成“音频峰值个数”**
2. **计数单位是“最大行程事件”**
3. **先做经典方法，不要直接上深度学习**
4. **必须输出中间结果，便于人工检查**
5. **参数都放配置文件中**
6. **每个模块都要有清晰函数接口**
7. **必须能在单个 `mp4` 上直接运行**
8. **必须能保存 ROI 并复用**
9. **必须支持异常检测和低置信度标记**
10. **默认情况下，单通道结果不直接进入正式总数**

---

## 17. 参考文献与链接

下面这些文献/资料主要用于指导公式和方法选择。构建时请优先参考这些高质量来源。

### 17.1 模板匹配 / 归一化互相关

- J. P. Lewis, **Fast Normalized Cross-Correlation**  
  链接：<https://scribblethink.org/Work/nvisionInterface/nip.pdf>

### 17.2 Lucas–Kanade / 图像对齐

- Simon Baker, Iain Matthews, **Lucas-Kanade 20 Years On: A Unifying Framework**  
  链接：<https://www.ri.cmu.edu/pub_files/pub3/baker_simon_2004_1/baker_simon_2004_1.pdf>

### 17.3 多模态融合分层

- Chih-Hao Wu et al., **Survey on audiovisual emotion recognition: databases, features, and data fusion strategies**  
  链接：<https://www.cambridge.org/core/services/aop-cambridge-core/content/view/5BA206CFFEC3BAE321842B8EB820E179/S2048770314000110a.pdf/div-class-title-survey-on-audiovisual-emotion-recognition-databases-features-and-data-fusion-strategies-div.pdf>

### 17.4 事件 / hit 与 ringing count 的区别

- Kai Du et al., **Experimental study on acoustic emission (AE) characteristics of rocks under different loading paths**  
  链接：<https://www.sciencedirect.com/science/article/abs/pii/S1365160919309293>

### 17.5 端点检测与双阈值思想

- Tian Zhang et al., **An overview of speech endpoint detection algorithms**  
  链接：<https://www.sciencedirect.com/science/article/abs/pii/S0003682X19309521>

---

## 18. 给 Codex 的最后一句话

请基于本规格直接生成一个**完整、可运行、可调试的 Python 项目**，优先保证：

- 结构清晰
- 先能跑通
- 中间结果可视化
- 不重复计数
- 有安全冗余与异常标记

第一版先保证在 `data/4.mp4` 上能稳定输出结果，然后再考虑泛化。
