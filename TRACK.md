# 保护地人类活动语义分割项目轨迹

最后更新：2026-07-21

## 1. 项目目标

利用 GF-6 四波段高分影像，在保护地范围内进行人类活动语义分割。当前模型输出 4 个类别值和 ignore：

| 标签值 | 含义 | TYPE24 来源 |
|---:|---|---|
| 0 | 保护地内背景 | 无人工活动图斑区域 |
| 1 | 农业开发 | 农业开发 |
| 2 | 建筑活动 | 居民点与其他活动、旅游开发、工业开发 |
| 3 | 交通开发 | 交通开发 |
| 255 | ignore | 保护地外、无效影像、能源、矿产、消失及不确定区域 |

养殖开发、能源开发和矿产资源开发暂不进入现行模型。底层重构标签仍保留原养殖值 2；训练时将其映射为 255 ignore，并将原建筑 3、交通 4 映射为 2、3。影像第 4 波段已确认是 NIR，不是 alpha。

## 2. 数据和样本演进

### 2.1 初版样本（历史，已删除）

初版完成了以下工作：

- 将 20 景原始大 TIFF 转换为 512×512 内部分块、ZSTD 无损压缩的四波段 GeoTIFF；
- 根据保护地范围和人工图斑生成对齐标签；
- 不复制大量小切片，只在 CSV 中记录 512×512 窗口坐标，训练时动态读取；
- 以保护地为单位划分 train/val/test；
- 所有人工图斑边界内外约 4 像素统一设为 255。

初版 `samples.csv` 共 10,744 个窗口：

| 划分 | 背景 | 农业 | 养殖 | 建筑 | 交通 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| train | 503 | 1,833 | 113 | 2,608 | 1,472 | 6,529 |
| val | 186 | 959 | 16 | 644 | 322 | 2,127 |
| test | 469 | 694 | 15 | 581 | 329 | 2,088 |

后来确认初版存在三个关键问题：

1. TIFF 没有声明 nodata，四波段全 0 的黑边被当成背景 0；
2. 统一 4 像素边界忽略带会大量吞掉狭窄交通图斑；
3. 只按保护地划分不能保证同一景影像不跨数据集。

### 2.2 v2 清单重平衡（历史，已删除）

v2 没有重做影像和标签，只对窗口清单限额和平衡，并增加代表性叠加图审计。清单从 10,744 缩减到 6,848：train 3,935、val 825、test 2,088。

这一版缓解了超大保护地和多数类别对训练的支配，但没有解决黑边、交通窄图斑和影像级泄漏，因此不再作为现行数据集。

### 2.3 当前重构数据集

当前数据由 `scripts/rebuild_training_samples.py` 生成，统一位于 `data/dataset`。

主要规则：

- 四个波段全部为 0 的像元视为无效影像，标签固定为 255；
- 保护地外、能源、矿产、消失图斑为 255；
- 农业、养殖、建筑采用 2 像素边界忽略带；
- 交通图斑向外扩 1 像素形成连续正样本走廊，外侧再设 2 像素 ignore halo；
- 以“影像—保护地”二部图的连通组划分数据，同时避免场景和保护地泄漏；
- 正样本要求影像有效率不低于 80%、监督区域不低于 15%、锚点类别不少于 32 像素；
- 背景样本要求影像有效率不低于 95%、监督区域不低于 75%，且不得含前景像元。

最终保留 9,686 个窗口：

| 划分 | 背景 | 农业 | 养殖 | 建筑 | 交通 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| train | 502 | 2,669 | 123 | 2,848 | 1,379 | 7,521 |
| val | 36 | 279 | 15 | 386 | 263 | 979 |
| test | 246 | 406 | 0 | 309 | 225 | 1,186 |

审计结果：20 份影像、标签和 valid mask 网格一致；无效影像中非 255 像元为 0；非法标签值为 0；场景泄漏和保护地泄漏均为 0。19 景进入最终 manifest，`1420428389` 因有效监督区域太少没有窗口通过门槛。

## 3. 历史训练记录

历史 checkpoint 和指标保留在 `runs/history/`，但对应旧样本已删除，仅用于回顾，不能直接与新数据集结果横向比较。

| Run | 数据 | 训练轮数 | 最佳轮次 | 最佳验证前景 mIoU | Macro F1 | 说明 |
|---|---|---:|---:|---:|---:|---|
| `deeplabv3_resnet50_v1` | 初版 | 6 | 2 | 0.2491 | 0.3761 | 早期基线 |
| `deeplabv3_resnet50_v2` | v2 流程 | 10 | 4 | 0.3198；全量复核 0.3259 | 0.4506 | 交通提升明显，养殖仍差 |
| `small_unet_v2` | v2 | 47 | 38 | 0.2709 | 0.4083 | 收敛较慢，低于 DeepLab v2 |

DeepLab v2 全验证集各类 IoU：背景 0.9286、农业 0.2605、养殖 0.0499、建筑 0.4395、交通 0.5536。该结果受旧黑边和旧标签策略影响，不能当作当前数据集基线。

### 3.1 当前数据集训练前准备（2026-07-21）

- 使用 1,000 个训练窗口、189,082,788 个有效像元重算 RGB-NIR 归一化参数；
- 统计 7,521 个训练窗口的 1,423,116,164 个有效监督像元：背景 90.59%、农业 6.24%、养殖 0.70%、建筑 1.11%、交通 1.36%；
- DeepLab/Small U-Net 统一采用 CE 权重 `[0.25, 0.5, 1.5, 1.0, 1.0]`，并继续配合前景 Dice 与 anchor-class balanced sampler；
- RTX 4000 Ada Laptop 12GB、PyTorch 2.5.1/CUDA 12.1 下，DeepLab 以 batch 8、BF16 完成两步训练和一步验证 smoke。

第一次正式运行使用训练集全局统计，5 轮内 train loss 从 0.922 降至 0.152，但最佳验证前景 mIoU 仅 0.035。诊断发现训练窗口 RGB 均值约 `[0.751, 0.697, 0.527]`，验证窗口仅 `[0.348, 0.321, 0.272]`；同时训练场景 `1420449612` 占全部训练窗口约 79%。该运行已停止并归档至 `runs/history/deeplabv3_resnet50_global_norm_failed/`。

修复内容：

- 新增 `data/dataset/scene_stats.json`，对 19 个实际使用场景分别计算 RGB-NIR mean/std；
- DataLoader 改为逐景归一化，验证场景不再使用被亮场景主导的全局统计；
- sampler 同时按 anchor class 和 scene 加权，最大三景的预期采样占比降至约 15.8%、14.7%、14.4%；
- 同一个旧第 4 轮 checkpoint 仅切换逐景归一化后，完整验证 mIoU 从 0.035 提升到 0.095，证明影像域差异是主要原因之一；
- 新流程 smoke 验证损失从旧流程的 14.17 降至 2.56；临时 smoke checkpoint 已删除，新正式 run 名称为 `deeplabv3_resnet50_scene_norm`。

## 4. 当前项目结构

```text
data/
├── raw/
│   ├── images/          # 原始 GF-6 TIFF，不直接用于训练随机读取
│   └── vector/
│       ├── pattern/     # 当前人工校正图斑
│       └── bound/       # 保护地边界
└── dataset/             # 唯一现行训练数据集
    ├── images/          # 分块压缩四波段 TIFF
    ├── labels/          # 0/1/2/3/4/255 标签
    ├── valid_masks/     # 影像有效区
    ├── manifests/       # samples.csv 与分组划分
    ├── audit/           # QA 报告和样本叠加图
    └── dataset_config.json
```

现行配置只有：

- `configs/deeplab.yaml`
- `configs/small_unet.yaml`

## 5. 当前遗留问题

1. **尚未完成逐景归一化后的正式训练。** 全局归一化失败运行已归档，不能作为当前模型结论。
2. **养殖测试集缺失。** 养殖高度集中在少数相互连通的场景/保护地；严格防泄漏后，测试集没有合格养殖窗口，当前不能报告 test aquaculture IoU。
3. **局部几何偏移仍可能存在。** 已知整体错位不多，但 1–2 米偏移对窄交通图斑仍敏感；交通走廊和 ignore halo 只能降低噪声，不能替代人工校正。
4. **人工图斑不是全覆盖地物标签。** 保护地内无图斑区域按背景处理，如果存在漏画的人类活动，会形成假负样本。
5. **类别分布仍不均衡。** 养殖明显稀缺，大场景仍贡献较多农业/建筑样本；训练继续使用 balanced sampler。
6. **归一化参数已按当前 manifest 重算。** 1,000 个训练窗口、189,082,788 个有效像元得到 mean `[0.751097, 0.697127, 0.527153, 0.600079]`，std `[0.085371, 0.102216, 0.145238, 0.244076]`。
7. **能源与矿产暂未建模。** 后续补充数据后再扩展类别，不建议现在用极少样本强行训练。

## 6. 下一步建议

1. 正式训练 DeepLab 当前基线；
2. 以验证集 mIoU、各类 IoU 和 40 个可视化切片共同判断；
3. 再训练 Small U-Net 作为结构对照；
4. 优先检查高损失交通窗口和漏检集中场景，再决定是否继续人工平移图斑；
5. 补充独立养殖保护地后，再建立可信的最终测试集。

## 7. 常用命令

```powershell
conda activate rs

# 审计当前数据集
python scripts\audit_rebuilt_samples.py

# 重算四波段统计
python scripts\compute_band_stats.py --max-windows 1000

# 训练
python train.py --config configs\deeplab.yaml
python train.py --config configs\small_unet.yaml

# TensorBoard
tensorboard --logdir runs --port 6006
```

## 8. 多传感器 8 类底层数据集重构（2026-07-21）

新的完整源数据位于 `G:\长江2024高分`。重构输出单独写入
`data/dataset_multisensor`，在审计通过前不修改旧的 `data/dataset`。

本轮规则：

- 使用 GF1、GF2、GF6 的 4 波段 RGB-NIR 预处理影像；共发现 58 个 TIFF，按 L1A 景号去重为 56 景；
- 完全忽略 shp 中的 `IMAGE`、`IMAGE23`、`IMAGE24` 等影像字段，图斑与全部现有影像按空间相交匹配；
- 同一图斑可以关联多景影像；图斑落在某景全黑无效区的关联会被剔除，另一景有真实像元时仍保留；
- `images` 只进行无损 512×512 内部分块和规范命名，不裁切、不重采样、不匀色、不改变像元值；GF1/GF2 从 G 盘重排，20 景 GF6 复用已逐像元验证的旧分块影像并建立 NTFS 硬链接，删除旧目录不会破坏新目录；
- 底层 `labels` 永久保存 0 背景、1 农业、2 养殖、3 居民点与其他活动、4 旅游、5 工业、6 交通、7 能源、8 矿产、255 ignore；
- 宽图斑采用 2 像素边界 ignore；交通向外扩 1 像素作为正类走廊，再设置 2 像素外侧 ignore halo；
- 四波段全 0、保护地外和“消失”图斑均为 255；
- 训练类别不写死到底层标签。`configs/deeplab_multisensor.yaml` 在读取时将 3/4/5 合并为建筑，将 6 映射为交通，并把 2/7/8 映射为 ignore；anchor sampler 使用同一套显式映射。

核心命令：

```powershell
# 1. 无损重排影像、空间匹配图斑并过滤黑边关联
python scripts\prepare_multisensor_sources.py --mode prepare --output-dir data\dataset_multisensor

# 2. 生成 8 类标签、valid mask、分组切分和窗口清单
python scripts\rebuild_training_samples.py --mode prepare `
  --image-dir data\dataset_multisensor\images `
  --pattern-shp data\dataset_multisensor\sources\patterns_merged.gpkg `
  --bound-shp "G:\长江2024高分\保护地边界\涉水保护地20280307.shp" `
  --output-dir data\dataset_multisensor --scene-field scene_id `
  --max-windows-per-feature 4

# 3. 底层结构审计与训练类别统计
python scripts\audit_rebuilt_samples.py `
  --image-dir data\dataset_multisensor\images `
  --dataset-dir data\dataset_multisensor
python scripts\compute_class_stats.py --config configs\deeplab_multisensor.yaml
```

最终生成结果：

- 51,795 个源图斑中，21,955 个与现有影像空间相交，形成 24,728 条初始图斑—影像关联；
- 其中 3,241 条关联因相交区域无非黑像元被剔除，最终保留 21,487 条有效关联、19,873 个唯一源图斑；
- 56 景均生成对齐的 label 和 valid mask；最终 manifest 有 21,401 个窗口、54 个实际出样场景和 84 个保护地；
- train/val/test 分别为 13,955 / 4,377 / 3,069 个窗口；基础清单保留 0–8 全部 anchor 类；
- 全量像元审计通过：网格不一致、黑边非 ignore、非法标签值、valid mask 抽样不一致、scene 泄漏和保护地泄漏均为 0；
- 12 张影像/标签叠加图位于 `data/dataset_multisensor/audit/sample_previews`。

### 8.1 不做 mean/std 的输入基线（2026-07-22）

考虑到 GF1/GF2/GF6 产品已经做过预处理与匀色，同时逐景统计容易被云、积雪、
黑边残留和亮度极端场景放大，新增 `configs/deeplab_multisensor_rawscale.yaml`。
该配置仍将 uint8 影像除以 255（保证网络输入量级稳定），但随后使用恒等变换，
不做全局或逐景 mean/std 标准化；训练时保留较轻的亮度、对比度、通道扰动和噪声增强。

两步训练、一步验证 smoke 已在 RTX 4000 Ada Laptop / PyTorch 2.5.1 CUDA 环境通过：
train loss 2.3732，val loss 2.3637。smoke 的验证批次不含完整类别，mIoU 仅用于检查
流程是否可运行，不能作为模型效果结论。正式结果应与
`configs/deeplab_multisensor.yaml` 的逐景标准化版本对照。

### 8.2 全场景受控混合划分（2026-07-22）

严格场景/保护地划分虽然可以检验域外泛化，但训练只使用 32 景。为让模型利用全部影像
的传感器、地域和色彩多样性，新增 `scripts/create_mixed_split.py`，从现有 manifest 生成
`data/dataset_multisensor/manifests/samples_mixed.csv`，不重建影像或标签。

混合划分在每景、每个原始 anchor 类别内部按约 85%/15% 分配 train/val；同一正样本图斑
产生的全部窗口保持同组，背景按 2048 像素空间块成组。结果为原始 train 18,166、val 3,235；
过滤养殖、能源、矿产 anchor 后，实际三类 train 17,985、val 3,200。训练覆盖 54/54 景，
验证覆盖 53/54 景；缺少有效验证的唯一场景只有被忽略的养殖 anchor 和一个背景窗口，
为保证该景进入训练而不拆分单样本。图斑跨集合泄漏为 0。

对应训练配置为 `configs/deeplab_multisensor_rawscale_mixed.yaml`。该实验把原严格 test 中的
场景也纳入训练，因此 mixed validation 只能评价已覆盖影像域内的分类观感，不能作为未知
场景泛化成绩，也不能再用原 test 宣称独立测试结果。

### 8.3 无真值的额外保护地完整推理（2026-07-22）

新增 `predict_extra_validation.py` 与 `src/humanimpact/full_inference.py`。模块只读取额外 GF
影像和保护地边界，不使用人工图斑；采用 512 像素窗口、384 像素步长进行重叠融合，输出
带地理参考和颜色表的分类 TIFF、RGB/预测叠加总览以及同一区域多景影像的一致性对照。
保护地外和全黑影像像素写为 255。当前三河湿地公园 GF1/GF6 结果位于 mixed run 的
`extra_validation` 目录，本次使用恢复训练后更新的 best epoch 14。

固定流程进一步整理为 `validate_extra_sites.py`、`src/humanimpact/extra_validation.py` 和
`configs/extra_validation_sites.yaml`，当前站点为安徽三河、陕西太华湖、贵州草海。mixed
训练配置已启用 `extra_validation`，训练完成后依次自动生成每个保护地的预测 TIFF、总览图、
摘要；同一保护地有多景影像时还会输出跨传感器一致性结果。站点失败只记录错误，不影响
已保存的训练 checkpoint。

使用单独训练 1 epoch 的 mixed 模型完成三站点对照：验证集 mIoU 为 0.5166。相较 best
epoch 14，1-epoch 在三河 GF1/GF6 的交通占比由约 8.2%/9.7% 增至 13.6%/16.1%，在太华湖
由 7.2% 增至 11.9%；草海格局接近，但建筑占比由 7.8% 增至 11.1%，视觉上更碎。该固定
站点观察暂不支持“epoch 14 已明显过拟合”，后期模型反而更克制；但草海属于训练场景，
只能用于拟合观感，三河和太华湖更适合观察未知场景泛化。
