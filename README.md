# G112-Diversity · 三模态目标检测

G112-Diversity 使用可见光、热红外和深度图检测复杂场景中的 12 类目标。**历史线上最佳成绩为 0.598**，对应第 226 次提交。可在[成绩记录](manifests/sprint_scores_1220.csv)和[最终配置](manifests/G112-Diversity.json)中通过 SHA-256 核对同一份提交。

这个私有仓库保存模型、训练与推理代码、后处理、评估工具、配置和实验记录。克隆后可直接做源码检查，用合成数据验证最后的重排和导出。**真实预测回放需要另行准备 6 个本地文件**。原图、标注、样本名单、模型权重、逐图预测和历史提交包均未上传。

## 快速开始

用已获授权的 GitHub 账号克隆仓库。在仓库根目录用 Python 3.10 或以上版本执行第一项检查，只需标准库。

```bash
git clone https://github.com/Guo-yapeng/G112-Diversity.git
cd G112-Diversity
python -I -B scripts/verify.py
```

该命令检查 [834 份历史文件的摘要](manifests/sources.sha256)、训练代码、40 个后处理函数与原实现的一致性、四套验证记录和线上成绩映射。通过时最后一行包含 `Release #226, historical score 0.598`。

要运行 CPU 示例，推荐用 [Conda 环境](environment.yml)。已有独立的 Python 3.10 环境时，也可用 `python -m pip install -r requirements.txt` 安装 NumPy 和 SciPy。

```bash
conda env create -f environment.yml
conda activate g112-replay
python -I -B -m unittest discover -s tests -v
python -I -B src/root/autodl-tmp/ML_test/v2_workspace/v2_metrics.py
```

[合成测试](tests/test_postprocess.py)涵盖同类框调分、跨类与保护类别、缺少配对证据、稳定排序和 ZIP 写入回读。评估器另有边界条件自测。以上命令无需 GPU 或赛题文件，也不会启动训练。

## 从输入到最终结果

```mermaid
flowchart TD
    A["RGB + 红外 + 深度 + 两路有效掩码"] --> B["DEIMv2-L 主检测器 · G28 / G29"]
    A --> C["D-FINE-L 辅助检测器 · S03 / G07"]
    B --> D["整图多尺度、翻转与 G43 局部窗口"]
    B --> E["G47 高分辨率复核"]
    B --> F["G83 中心热图与 12 视图"]
    D --> G["G45 / G49 候选融合与排序"]
    E --> G
    C --> G
    G --> H["G62 前景复核"]
    H --> I["G68 邻图调分 · G81 定位修正"]
    I --> J["G88–G95 几何投票、分数校准与补漏"]
    F --> J
    F --> K["G111 同窗镜像配对与备选框"]
    J --> K
    K --> L["G110 估计重复度 · G112 多样性重排"]
    L --> M["results.zip · 每图 100 行"]
```

- **三模态融合**。主检测器以 RGB 为主干，在步长 8、16、32 的特征图上，分别用红外和深度的有效覆盖率及学习得到的门控值控制残差。某路传感器在局部完全失效时，该路在对应位置的残差为零。
- **双检测器**。G28 用于折内验证和高分辨率分支，G29 从同一份 COCO 预训练权重独立做全量训练。D-FINE-L 提供额外整图候选，补充主检测器的判断。整图与局部窗口的预测统一映射到原图坐标。
- **场景参考与校准**。G68、G81 从训练参考库检索相似场景，调整分数与位置。随后结合多视图一致性、中心热图和前景证据修正候选。历史辅助划分曾使用无标签测试集的分布统计，具体边界见[数据处理](docs/03_数据处理.md)。
- **最终重排**。在 G95 的 100 个框中，G111 用镜像配对提供的位置假设最多替换 5 个低分框。G110 比较排在前面的同类框，G112 使用 `balance` 对分数做 `sigmoid(logit(score) + delta)` 更新并稳定降序排列。类别 7、11 在这一步保持原值。

## 代码导航

| 想了解的环节 | 从这里开始 |
| --- | --- |
| 数据准备与场景划分 | [构建 v2 数据](scripts/build_v2.py) · [数据处理说明](docs/03_数据处理.md) |
| 主检测器与训练 | [七通道网络](src/root/autodl-tmp/ML_test/v2_workspace/g28_model.py) · [折内训练](src/root/autodl-tmp/ML_test/v2_workspace/g28_train.py) · [全量训练](src/root/autodl-tmp/ML_test/v2_workspace/g29_train.py) |
| 辅助检测器 | [D-FINE 门控](src/root/autodl-tmp/ML_test/scripts/train_dfine_gated.py) · [模型适配](src/root/autodl-tmp/ML_test/v2_workspace/v2_entry.py) · [G07](src/root/autodl-tmp/ML_test/v2_workspace/g07_train.py) |
| 局部与高分辨率推理 | [G43](src/root/v2_g43_1219_a) · [G47](src/root/v2_g47_1219_a) · [G83](src/root/v2_g83_1220_a) |
| 前景、场景参考与几何校准 | [上游步骤](scripts/upstream.py) · [G68](scripts/kernels/local68.py) · [G81](scripts/kernels/combine81.py) · [G95](scripts/kernels/local95.py) |
| 最终候选与分数 | [G111](scripts/kernels/modes111.py) · [G110](scripts/kernels/diversity110.py) · [G112](scripts/kernels/mixture112.py) |
| 回放与提交格式 | [末段回放](scripts/replay.py) · [导出与回读](scripts/kernels/export49.py) · [提交检查器](src/root/autodl-tmp/ML_test/scripts/check_submit.py) |
| 来源追踪 | [权重来源与摘要](manifests/weights.csv) · [模块依赖](manifests/module_edges.json) · [后处理函数来源](manifests/kernels.json) |

## 有本地归档时回放历史结果

以下示例假定仓库与 `G112_Diversity_Reproduction/` 在同一父目录。路径可以改为其他已授权的本地目录。无需把私有文件复制到 Git 工作区。

| 本地归档的 `inputs/` 文件 | 用途 |
| --- | --- |
| `G62-Foreground.zip` | 前景复核后的初始候选 |
| `TestRoute_features.npz` | G68 场景参考特征 |
| `TestFull_tracks.npz` | G81 定位证据 |
| `TestFull_views.npz` | G83 的 12 视图及区域坐标 |
| `calibrator.npz` | 已拟合的分数校准参数 |
| `TestFull_logits.npz` | 局部复核输出 |

第一条命令只核验输入和历史提交。第二条从 G62 的候选开始计算，写入独立的 `out/results.zip`。

```bash
python -I -B scripts/verify.py --inputs ../G112_Diversity_Reproduction/inputs --result ../G112_Diversity_Reproduction/results/results.zip
python -I -B scripts/replay.py --inputs ../G112_Diversity_Reproduction/inputs --strict --output out/results.zip
```

- 只有六项输入时，第一条命令可省略 `--result` 及其路径。`--strict` 会核对 G95 和 G112 的浮点数组以及最终 ZIP 的摘要，生成预测时不读取历史答案。
- 历史 ZIP 的 SHA-256 为 `717818abe33142658d03ce678e3a02416cdf2fa82769d7807bf64cc4b527cf8f`。包内有 1,000 个 TXT，每个 100 行，每行依次为 `class_id cx cy width height score`，坐标归一化。
- 跨平台的 BLAS 或 zlib 差异可能改变摘要。需进一步排查时，可将 `--strict` 换成 `--reference ../G112_Diversity_Reproduction/results/results.zip`，分别比较 TXT 字节和数值。只做数值比对无法证明 ZIP 完全相同。
- 独立新实验使用 `--new-run` 和新的 `--output` 路径，跳过与历史结果的相等性检查。不要用 `python -O`，部分历史函数依赖断言。

## 训练、实验与适用范围

| 历史线上版本 | G68-Neighbor | G81-Peak | G95-Rescue | G112-Diversity |
| --- | ---: | ---: | ---: | ---: |
| 平台显示分数 | 0.595 | 0.596 | 0.597 | **0.598** |

在 [Route 折内验证](manifests/history/G112/Route/scores.csv)的 667 张图上，G95 基线 mAP 为 45.1877%，G112 为 45.3190%，增加约 0.1313 个百分点。线上显示分数与折内 mAP 使用不同数据和尺度，不能把线上差值直接归因于单个模块。

按主题阅读 [模型演进](docs/01_模型演进路线.md)、[环境配置](docs/02_环境配置.md)、[网络结构](docs/04_模型结构与创新.md)、[训练策略](docs/05_模型训练.md)、[推理与集成](docs/06_推理与模型集成.md)、[完整归档教程](docs/07_完整复现教程.md)和[消融分析](docs/08_实验成绩与消融分析.md)。

如需从原图训练，另需赛事授权数据、标注修订与划分清单、上游缓存、冻结先验和相应权重。完整训练流程使用 Linux、单卡 CUDA 环境与 [训练依赖](requirements-training.txt)。`src/root/` 保留历史目录结构以便追溯，旧调度脚本依赖原路径。请在隔离环境里按 [分阶段入口](scripts/stages.sh) 和完整归档教程运行。仅克隆本仓库无法从零生成历史提交。

## 第三方代码与资料范围

[DEIMv2](src/root/v2_g28_1219_a/deimv2/LICENSE.md) 保留上游许可及版权说明，按其许可限非商业用途。仓库中的 `deimv2.tar.gz` 只含上游源码和配置，用于校验原始版本。三模态传感器分支、门控与 12 类检测适配在项目工作区中实现。D-FINE 代码与相应 [Apache 2.0 许可](src/root/autodl-tmp/ML_test/vendor/dfine/LICENSE) 一并保留。模型权重和赛题数据的使用遵循各自授权，勿提交本地数据、访问凭证或个人资料。
