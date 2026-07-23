# 人类活动语义分割阶段训练结果

更新日期：2026-07-22

## 阶段结论

- **当前首选基线仍是 DeepLabV3-ResNet50 mixed 第 14 轮**：前景 mIoU 为 **0.8492**、前景 Macro-F1 为 **0.9166**；固定 40 个验证切片的平均 mIoU 为 **0.7891**，指标和视觉观感方向一致。
- **SegFormer-B2 手动停止于第 30 轮**：前景 mIoU 为 **0.8074**，比 DeepLab mixed 低 0.0418；固定切片平均 mIoU 为 **0.7330**。它还没有超过 DeepLab，但第 19—30 轮 mIoU 从 0.7554 持续升至 0.8074，尚无明显过拟合证据。
- **数据与划分方式带来的提升大于单纯更换模型**。旧数据集、严格按场景划分和 mixed 划分的指标不可横向等价比较；mixed 的训练集和验证集可来自同一景影像，因此分数主要反映“已覆盖影像域内”的拟合效果，并非未知场景泛化精度。
- **extra validation 支持 DeepLab 当前更稳，但不能代替精度验证**。三处保护地没有可靠像素真值；其中草海影像还来自训练数据集，只能看空间格局。三河跨传感器结果中，DeepLab 的前景同类一致率和交通 IoU 均高于当前 SegFormer。

## 训练历程与主要指标

`mIoU` 和 `Macro-F1` 均只对前景类别求宏平均，不包含背景。不同数据版本或划分下的分数只用于阶段诊断。

| 阶段 / 模型 | 数据与划分 | 最佳轮次 | 前景 mIoU | 前景 Macro-F1 | 评价 |
| --- | --- | ---: | ---: | ---: | --- |
| DeepLab v1 | 旧样本，5 个前景类 | 2 | 0.2491 | 0.3761 | 第一版基线 |
| DeepLab v2 | 旧样本，buffer/采样改进 | 4 | 0.3259 | 0.4579 | 交通提升，养殖仍不可靠 |
| Small U-Net v2 | 与 v2 相同 | 38 | 0.2709 | 0.4083 | 未超过 DeepLab v2 |
| DeepLab 全局归一化 | 旧数据，场景分布失衡 | 4 | 0.0351 | 0.0641 | 失败实验；训练/验证亮度域差异严重 |
| DeepLab 逐景归一化 | 旧数据，严格场景划分 | 3 | 0.1171 | 0.1907 | 未解决跨景域差异 |
| DeepLab 3 类 + 增强/限景采样 | 旧数据，严格场景划分 | 1 | 0.2925 | 0.4360 | 去除养殖后改善，但很快过拟合 |
| DeepLab 多传感器 rawscale | 新 8 类底层标签，严格场景划分 | 6 | 0.3689 | 0.5125 | 更可信的跨景验证；交通仍最弱 |
| DeepLab mixed 1 epoch | 新数据，3 类 mixed | 1 | 0.5166 | 0.6687 | 预测偏激进，适合观察早期模型 |
| **DeepLab mixed** | 新数据，3 类 mixed | **14** | **0.8492** | **0.9166** | **当前综合最佳** |
| SegFormer-B2 mixed | 与上行相同，手动停止 | 30 | 0.8074 | 0.8911 | 尚未超过 DeepLab；仍在缓慢改善 |

严格场景划分的 DeepLab 多传感器模型在第 6 轮后 train loss 继续下降，而 val loss 上升，最终 early stop；这是较明确的跨场景过拟合。mixed 下的两个主模型则没有出现同样现象。

## 当前两个 mixed 模型的细分类别表现

| 模型 | val loss | 农业 IoU | 建筑 IoU | 交通 IoU | 背景 IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DeepLab，第 14 轮** | **0.2719** | **0.9093** | **0.8965** | **0.7419** | **0.9762** |
| SegFormer，第 30 轮 | 0.3566 | 0.8849 | 0.8419 | 0.6954 | 0.9692 |

| 模型 | 农业 P / R | 建筑 P / R | 交通 P / R |
| --- | ---: | ---: | ---: |
| **DeepLab，第 14 轮** | **0.9465 / 0.9585** | **0.9366 / 0.9545** | **0.8134 / 0.8941** |
| SegFormer，第 30 轮 | 0.9305 / 0.9475 | 0.8966 / 0.9324 | 0.7814 / 0.8634 |

两者最难的类别都是交通。交通图斑窄、对 1—2 米几何偏移敏感；即使采用走廊扩张与 ignore halo，IoU 仍会受到人工边界和影像配准误差的明显压制。

## valid_tiles：DeepLab 的固定切片表现更稳定

40 个切片使用相同随机种子和选样规则，可用于直接比较 mixed 模型。

| 模型 | 40 片平均 mIoU | 中位数 | `< 0.5` 切片数 | 农业 / 建筑 / 交通平均 mIoU |
| --- | ---: | ---: | ---: | ---: |
| DeepLab 1 epoch | 0.3683 | 0.3918 | 26 | 0.2861 / 0.3886 / 0.4364 |
| **DeepLab 第 14 轮** | **0.7891** | **0.8442** | **4** | **0.7195 / 0.8042 / 0.8491** |
| SegFormer 第 30 轮 | 0.7330 | 0.7929 | 6 | 0.7019 / 0.7235 / 0.7761 |

DeepLab 第 14 轮整体更贴近现有人工标签，建筑与交通尤其明显；SegFormer 已能恢复主要空间结构，但局部边界更碎，少数农业斑块会出现范围偏差。由于标签边界本身较粗，这里评价的是“对现有标签的一致性”，不等同于绝对地物真实性。

### DeepLab mixed，第 14 轮

![DeepLab mixed validation tiles](runs/deeplabv3_resnet50_multisensor_3class_rawscale_mixed/valid_tiles/valid_tiles_01.png)

### SegFormer-B2 mixed，第 30 轮

![SegFormer mixed validation tiles](runs/segformer_b2_multisensor_3class_rawscale_mixed/valid_tiles/valid_tiles_01.png)

## extra validation：用于看格局与稳定性，不是精度评分

保护地完整预测不使用手工图斑。下表中的“前景占比”是模型预测为农业、建筑或交通的有效像元比例，没有真值时不能解释为真实开发强度。

| 模型 | 三河 GF1 | 三河 GF6 | 太华湖 | 草海 |
| --- | ---: | ---: | ---: | ---: |
| DeepLab 1 epoch | 16.30% | 16.73% | 12.45% | 49.79% |
| **DeepLab 第 14 轮** | **8.49%** | **10.22%** | **7.80%** | **44.13%** |
| SegFormer 第 30 轮 | 7.72% | 10.44% | 12.22% | 45.29% |

- **三河（GF1 + GF6）**：DeepLab 第 14 轮与 SegFormer 的总前景规模接近，但 SegFormer 在两景之间的前景同类一致率为 36.73%，低于 DeepLab 的 43.01%；交通跨传感器 IoU 分别为 0.3782 和 0.4495。背景占比很高，因此 91%—93% 的总体一致率参考价值有限。
- **太华湖（GF1）**：SegFormer 的前景占比明显更高，主要来自交通（10.74% 对 DeepLab 的 7.15%）。图上表现为对堤岸、道路等线状结构更激进；可能提高召回，也可能增加误报，需要人工抽查判定。
- **草海（训练数据内影像）**：两者总体格局接近，前景占比只差 1.16 个百分点；SegFormer 的农业、建筑和交通占比分别为 34.44%、8.22% 和 2.63%，DeepLab 为 33.72%、7.79% 和 2.62%。该站点不能证明未知区域泛化。
- **1 epoch 对照**：早期 DeepLab 在三个站点都更激进，尤其三河交通；后期模型显著抑制零散误报，但也可能损失未标注或弱纹理活动目标。

### 三河跨传感器对照（灰：背景一致；绿：前景同类一致；红：不一致）

![DeepLab cross-sensor comparison](runs/deeplabv3_resnet50_multisensor_3class_rawscale_mixed/extra_validation/三河/cross_sensor_comparison.png)

![SegFormer cross-sensor comparison](runs/segformer_b2_multisensor_3class_rawscale_mixed/extra_validation/安徽三河国家湿地公园/cross_sensor_comparison.png)

## 限制与下一步

1. **mixed 分数偏乐观**：同一景影像可以同时贡献训练和验证窗口，虽然同一原始图斑/空间组没有被拆开，但验证并非场景独立。
2. **人工图斑不是完整真值**：漏画活动会被当成背景；边界偏移会压低 IoU，交通受影响最大。因此最终业务判断必须结合完整区域观感和人工抽查。
3. **extra validation 没有可靠真值**：跨传感器一致也不代表正确，两景的日期、传感器、配准和真实变化都会造成差异。
4. **当前推荐**：保留 DeepLab mixed 第 14 轮作为生产候选基线；SegFormer 第 30 轮作为结构对照，不删除 checkpoint。下一轮优先建立少量人工复核点或保护地级独立测试集，再决定继续训练 SegFormer、做模型集成，还是调整交通后处理阈值。

## 结果位置

- DeepLab mixed：`runs/deeplabv3_resnet50_multisensor_3class_rawscale_mixed/`
- DeepLab mixed 1 epoch：`runs/deeplabv3_resnet50_multisensor_3class_rawscale_mixed_1epoch/`
- SegFormer-B2 mixed：`runs/segformer_b2_multisensor_3class_rawscale_mixed/`
- 历史实验：`runs/history/`

