# weights/

把官方预训练权重放在这里（不纳入版本库）：

- `depth_anything_v2_metric_hypersim_vits.pth` — metric 分支（默认）
  来源：https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth
- `depth_anything_v2_vits.pth` — relative 分支
  来源：https://github.com/DepthAnything/Depth-Anything-V2#pre-trained-models

`settings.py` 的 `da_weights` / `relative_da_weights` 指向这两个文件。
