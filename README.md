# 保护地人类活动语义分割

项目使用 GF1/GF2/GF6 RGB+NIR 四波段影像，对保护地内人类活动进行语义分割。

完整的数据制作、训练历史、指标和遗留问题见 [TRACK.md](TRACK.md)。

## 当前目录

```text
G:\长江2024高分\  工作区外的完整原始影像、图斑和保护地边界
data/dataset/   保留的旧 GF6 数据集
data/dataset_multisensor/  新建的 56 景多传感器 8 类底层数据集（现行）
configs/        当前 DeepLab 与 Small U-Net 配置
runs/history/   旧数据集的历史训练结果
runs/           后续当前数据集训练结果
scripts/        当前样本重构、审计和波段统计工具
src/            模型无关训练框架和模型插件
```

## 环境

```powershell
conda activate rs
```

## 数据集审计

```powershell
python scripts\audit_rebuilt_samples.py `
  --image-dir data\dataset_multisensor\images `
  --dataset-dir data\dataset_multisensor
```

底层标签固定保留 0 背景、1–8 原始 TYPE24 一级类和 255 ignore。当前多传感器训练配置在读取时把 3/4/5 合并为建筑，把 6 映射为交通，并把 2/7/8 映射为 255；底层 TIFF 和基础 manifest 不会因此被改写。

## 训练

```powershell
python train.py --config configs\deeplab.yaml
python train.py --config configs\small_unet.yaml
python train.py --config configs\deeplab_multisensor.yaml
python train.py --config configs\deeplab_multisensor_rawscale.yaml
python train.py --config configs\deeplab_multisensor_rawscale_mixed.yaml
```

`deeplab_multisensor_rawscale.yaml` 用于检验原始匀色成果：输入只把 uint8
除以 255 缩放到 `[0, 1]`，不再执行全局或逐景 mean/std 标准化。原逐景标准化
配置继续保留，便于两组结果做 A/B 对照。

混合划分版本由下面的命令生成；它让全部可用影像景参与训练，适合比较已覆盖影像域内的
分类观感，但其验证分数不是“全新影像”泛化指标：

```powershell
python scripts\create_mixed_split.py
```

对额外影像仅按保护地边界执行完整滑窗预测（不使用手工图斑）：

```powershell
python predict_extra_validation.py `
  --checkpoint runs\deeplabv3_resnet50_multisensor_3class_rawscale_mixed\best.pt `
  --image-dir data\extra_validation `
  --boundary data\extra_validation\边界.shp `
  --output-dir runs\deeplabv3_resnet50_multisensor_3class_rawscale_mixed\extra_validation `
  --batch-size 16
```

固定三保护地批量验证：

```powershell
python validate_extra_sites.py `
  --checkpoint runs\<run_name>\best.pt `
  --sites-config configs\extra_validation_sites.yaml
```

在训练配置中设置 `extra_validation.enabled: true` 后，训练正常结束或 early stopping 后会自动
使用 `best.pt` 调用同一模块，成果写入 `runs/<run_name>/extra_validation/`。站点、边界和影像
清单集中维护在 `configs/extra_validation_sites.yaml`。

训练结束后会在 `runs/<run_name>/valid_tiles/` 自动生成验证集组合图。实时日志：

```powershell
tensorboard --logdir runs --port 6006
```

## 重建多传感器数据集

图斑与影像只按空间关系匹配，不使用 shp 中的影像字段。相交区全黑的图斑—影像关联会被剔除。

```powershell
python scripts\prepare_multisensor_sources.py --mode prepare `
  --output-dir data\dataset_multisensor

python scripts\rebuild_training_samples.py --mode prepare `
  --image-dir data\dataset_multisensor\images `
  --pattern-shp data\dataset_multisensor\sources\patterns_merged.gpkg `
  --bound-shp "G:\长江2024高分\保护地边界\涉水保护地20280307.shp" `
  --output-dir data\dataset_multisensor --scene-field scene_id `
  --max-windows-per-feature 4
```

原始 G 盘数据不会被修改；两个命令都支持跳过完整成果后续跑。
