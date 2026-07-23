# 验证集预测组图模块

入口：`visualize_validation.py`

该模块与具体模型结构解耦。它从训练框架生成的 checkpoint 中读取：

- `config.model.name`：模型注册名；
- `model`：模型参数；
- 波段、归一化参数、类别名称和验证 manifest。

因此 `small_unet`、`deeplabv3_resnet50` 以及以后通过模型注册表加入的插件模型均使用同一命令：

```powershell
python visualize_validation.py --checkpoint runs\<run_name>\best.pt
```

常用覆盖参数：

```powershell
python visualize_validation.py `
  --checkpoint runs\<run_name>\best.pt `
  --manifest data\dataset\manifests\samples.csv `
  --output-dir runs\<run_name>\valid_tiles `
  --num-tiles 40 `
  --tiles-per-figure 8 `
  --min-target-pixels 64 `
  --seed 42
```

默认从四个前景类别各随机选择 10 个真实标签像素不少于 64 的验证切片。抽样不使用模型分数，避免只展示效果好的样本。

输出：

```text
runs/<run_name>/valid_tiles/
├── valid_tiles_01.png
├── valid_tiles_02.png
├── valid_tiles_03.png
├── valid_tiles_04.png
├── valid_tiles_05.png
└── selection.csv
```

每个切片依次展示 RGB、真实标签叠加和预测标签叠加。`selection.csv` 保存样本、类别、真实目标像素数和切片前景 mIoU。

训练配置中的 `validation_visualization.enabled: true` 会在正常训练结束或 early stopping 后自动调用同一个独立模块。设为 `false` 可关闭自动生成，之后仍可使用上述命令手动执行。
