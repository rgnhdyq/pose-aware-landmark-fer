# 智能表情识别系统

《智能科学新技术》综合实践 · 实验五

系统识别自然、微笑、惊讶、皱眉和嘟嘴五种可见面部动作。默认使用 MediaPipe、图像 CNN、关键点和动作系数，无需个人校准。分数反映与训练标签的匹配程度，不用于推断心理状态。

GitHub 版附带原版融合权重和仅用公开数据训练的增强权重。在 1,995 张筛选测试图中，公开增强版判对 1,881 张，准确率 **94.29%**，宏平均 F1 为 **84.29%**，嘟嘴召回率为 **21/39（53.85%）**。部分动作标签经过规则筛选，这些结果仅供同一测试集上的模型对照。

## 首次启动

在项目根目录打开终端，安装 Python 依赖并下载 MediaPipe 官方人脸模型。下载工具会校验文件的 SHA-256，已有匹配文件时会跳过下载。

```powershell
python -m pip install -r requirements.txt
python -m tools.download_model --backend mediapipe
python web_app.py --images
```

图片模式不打开摄像头。实时演示可运行 `python web_app.py`。识别不需要下载训练数据，旧版 HRFFA 对照实验可另行运行 `python -m tools.download_model --backend hrffa`。

## 启动和演示

| 在项目根目录运行 | 功能 |
|---|---|
| [启动表情识别系统.bat](启动表情识别系统.bat) | 打开摄像头，可在页面中切换至本地视频或图片 |
| [启动图片识别.bat](启动图片识别.bat) | 等待选图、拖入图片或 Ctrl+V 粘贴，不自动开启摄像头 |
| [查看表情标记汇总.bat](查看表情标记汇总.bat) | 汇总最近一次手动标记，比较各模式在同一批画面上的命中情况 |

1. 选择输入源。有多个人时，点击人脸列表中的 ID 可切换查看对象。
2. 导入视频后可拖动进度条并暂停。使用图片或暂停画面对比分类模式，避免把不同瞬间的表情差异计为模型差异。
3. 点击「隐藏标注」隐藏所有人脸的关键点、边框、预测文字和画面角标。此时「保存截图」会保存无标注画面。「显示标注」恢复之前的显示组合。
4. 展开「标记当前表情」记录实际标签和特征。评估时使用未参与训练的新片段，并按人或拍摄场次划分训练集和测试集。
5. 使用页面右上角「退出系统」结束服务并释放摄像头。

## 实验报告和 PPT 素材

**先看 [实验资料索引](outputs/history/实验资料索引.md)**，再用 Excel 打开 [实验指标汇总](outputs/history/实验指标汇总.csv)。汇总表按任务和评测集分组，含准确率、宏平均 F1、各组关注类别的召回率和原始结果路径。

| 准备说明的问题 | 资料 |
|---|---|
| 为什么从七类情绪改为五种动作 | [旧版混淆矩阵](outputs/history/deploy_v4_mediapipe_seven_cm.png) 和汇总表 B 组中的自然误报 |
| 为什么采用融合方案 | 汇总表 A 组，比较仅图像 CNN、仅关键点、原版融合与增强融合 |
| 加入手动标记的影响 | 比较 A 组中两个增强方案，控制网络和测试集相同 |
| 目前的识别局限 | 索引中的五类混淆矩阵、测试集分布和标签来源 |

另有一组本地实验加入了 18 帧个人动作标记。这组模型未随仓库发布，在 1,995 张经筛选的公开测试图中判对 1,882 张，整体准确率 94.34%，宏平均 F1 为 84.70%。嘟嘴共 39 张，识别出 22 张，召回率 56.41%。部分动作标签通过特征规则筛选，这些结果仅用于同一口径下的对照，不能直接当作陌生用户的实时准确率。

## 模型流程

1. [特征提取](core/feature_extractor.py) 将 MediaPipe 的人脸关键点映射到 68 点，得到 136 维归一化坐标和 51 项面部动作系数。结合双眼位置对齐人脸，得到 48 × 48 灰度图。
2. [五类融合网络](core/fusion_v8.py) 用 CNN 提取 64 维图像特征，用全连接网络提取 48 维关键点特征。拼接后进行五分类，两个单独的分支也可以给出预测。
3. [嘟嘴增强](core/pout_trial.py) 用 136 维坐标和 51 项动作系数训练多分类逻辑回归，适度调整嘟嘴分数并保持其余四类的相对比例。原网络冻结。公开版只使用 6,159 条公开训练记录。本地对照实验的 18 帧个人标记合计按 6 个同类样本加权，个人截图未用于训练 CNN。
4. [多人跟踪](core/multi_face_tracker.py) 为每张脸维护独立记录。[时序分析](core/temporal_analyzer.py) 对连续视频做平滑、防抖和趋势统计。静态图片显示单帧结果。

## 环境和测试

以下命令均在项目根目录运行。本机使用 Windows、Python 3.14 和 PyTorch 2.10 CPU 测试。已有可用环境可直接启动。新环境使用 `python -m pip install -r requirements.txt` 安装依赖。浏览器自动化测试还需 Playwright 和 Chromium。依赖可选 HRFFA 权重或本地数据集的测试会在缺少相应资源时跳过。

```powershell
python web_app.py
python web_app.py --images
python web_app.py --source "D:\Videos\demo.mp4"
python -B -m unittest discover -q
```

以上前三条是独立的启动方式，任选一条。默认使用增强融合。`--v8` 单独启动原版五类模型。离线运行公开版需要 `models/face_landmarker.task`、`models/public_v8_pout.pt` 和 `models/deploy_v8_fusion_pout.pt`。若目录内有本机专用的 `models/trial_v8_pout.pt`，系统优先加载它。该文件、原始图像、个人标记和训练缓存均不随仓库发布。

## 训练与复测

演示无需重训。以下命令会更新对应的缓存、权重或报告。定稿评测快照保存在 [outputs/history](outputs/history/)，不随训练覆盖。

| 目的 | 在项目根目录运行 | 输入或限制 |
|---|---|---|
| 查看数据来源和划分 | [数据说明](data/README.md) | RAF-DB、CK+ 和 V_Expression |
| 重建特征缓存 | `python -m training.prepare_v8` | 需要原始图像、v4/v5 特征与划分表、本机 V_Expression 缓存。已有 `data/v8_faces.parquet` 可跳过 |
| 训练五类融合网络 | `python -m training.train_v8` | 读取特征缓存、[动作筛选规则](training/v8_labels.py)和[训练筛选清单](data/v8_pout_screen.csv) |
| 仅重训公开版动作和坐标分支 | `python -m training.train_pout_trial --public-only` | 使用公开训练分区和原版融合权重，固定 C=0.025、类别权重指数 0.25，不读取个人标记 |
| 本地定稿对照实验 | `python -m training.train_pout_trial` | 需要原版融合权重、特征缓存、筛选清单、本机的 `data/local_pout_sessions.json` 和对应的 18 帧标记。不会自动使用新增标记 |
| 评估独立视频 | `python -m tools.benchmark_video 清单.csv` | UTF-8 清单列为 `video,start_sec,end_sec,label`，英文标签为 `neutral,smile,surprise,frown,pout` |

`outputs/snapshots/` 保存手动截图，`outputs/stability_logs/` 保存录制的时序日志。手动标记位于 `%LOCALAPPDATA%\SSPU-Expression\annotations`。只分享作业时，请先检查截图、日志、训练数据和个性化模型是否需要一并提供。
