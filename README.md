# My_code_13 · 大画幅 DA 米制深度：连续分块 + 全局坐标先验 + 整图融合

输入一幅 3672×5496 的测量大图，输出同一坐标系的一幅米制深度图。

与 My_code_12 的唯一结构性区别在**输入怎么切**：12 用 4×2「分相」把一帧拆成 8 张 1/8 稀疏、位置被随机抖动的子图；13 改成 **连续分块**（518×518），每块都是完整分辨率的局部图像，块与块之间不重叠、不交错。其余部分（DA V2 metric 头、米制 GT、分箱指标、每轮测试与实拍）保持一致。

## 为什么改成连续分块

设裁剪区为 H×W，相位网格为 a×b：

| | My_code_12（交错分相） | My_code_13（连续分块） |
|---|---|---|
| 一块覆盖的图像内容 | 整幅 FOV，只取 1/8 像素 | 518×518 的连续局部 |
| 1 个 part 像素对应原图 | a×b 个像素中的 1 个（默认 4×2） | 1 个像素 |
| ViT patch（14 px）覆盖 | 原图 56×28 | 原图 14×14 |
| DPT 1/4 输出的定位精度 | 原图 ~14×7 px | 原图 ~3.5×3.5 px |
| 相邻 part 采样位置 | 每格随机置换，抖动 ±1 行、0–3 列 | 规则网格 |
| 每帧前向次数 | 8 | 96（8×12，含 28 px 重叠，可调 chunk） |

交错分相把 **DA 的有效空间分辨率降低了 8 倍**，还引入采样位置噪声，深度边界只能定位到十几个像素；连续分块保持原生分辨率，代价只是前向次数变多（可分批、可 checkpoint）。

## 重叠与羽化

`tile_overlap=28` 时步长 `stride = 518 − 2×28 = 462`，相邻块共享 56 px 的过渡带：

| | 无重叠（旧） | 重叠 28（现在） |
|---|---:|---:|
| 块数（3672×5496） | 88（8×11） | 96（8×12） |
| 填充 | 472×202（+17.6% 面积） | 80×104（+4.2%） |
| 每块覆盖 | 独立，边界处无上下文 | 每侧多 28 px 邻块内容 |
| 回拼 | 直接写回（硬切） | 余弦/线性窗加权平均 |
| 拼接处相邻像素跳变 | **1.0**（整块差） | **0.018**（≈ 1/56） |

最后一行是实测：把每块填成不同的常数再回拼，测相邻列的最大差值；无重叠时就是块间差，
有重叠时被 56 px 的过渡带摊开。回拼用 `F.fold` 累加 + 常数权重图相除，可反传，全帧约 0.1 s。

位置编码仍是整幅图归一化的 `(v, u)`：`Conv2d(2 → embed_dim, k=14, s=14)`、零初始化，
加在 DINOv2 位置编码之前。重叠解决的是"边界处没有上下文"，坐标编码解决的是"同一物体在不同
位置被预测成不同深度"，两者互补。

## 结构

```
frame (H, W)
  └─ pad 到 tile 的整数倍 (reflect)
      └─ split_tiles → (N, 518, 518)        连续、行优先
          └─ 每块 + 全局坐标编码 (v,u) → DA V2 (shared weights)
              └─ stitch_tiles → (H, W) 粗深度
                  └─ TileFusion（1/4 尺度，轻量）→ (H, W) 最终深度
                      └─ 整图 L1 + 边缘 + 可选多尺度损失
```

- **位置编码**：`coord_embed = Conv2d(2, embed_dim, 14, stride=14)`，输入是**整幅图**归一化到 [-1,1] 的 (v,u)。同一场景点在任意块里坐标一致；零初始化，不改变预训练行为。
- **融合模块**：`TileFusion` 在 1/4 尺度上串联 3 层 3×3 卷积（16 通道），输入为粗深度、测量图、拼缝掩码，输出残差再加回全分辨率。末层零初始化，训练起点等于"不融合"。
- **损失**：整图 L1（米）+ 0.1×一阶差分；可选 `depth_ms_weight` 开多尺度。

## 文件

| 文件 | 作用 |
|---|---|
| `settings.py` | 全部运行参数（数据、分块、DA、训练、输出） |
| `data.py` | 读数、黑电平/白电平/增益、sRGB→线性、配对、resize/裁剪 |
| `tiles.py` | pad / split / stitch / 全局坐标 / 拼缝掩码 / 网格预览 |
| `fusion.py` | 轻量融合头 |
| `model.py` | DA 包装、坐标编码、分块前向、权重加载 |
| `metrics.py` | 损失、AMP、分箱统计 |
| `outputs.py` | 单帧拼图、`metrics.json`、`depth_bins.csv/png`、训练曲线 |
| `train.py` | 训练循环：每轮后跑测试集 + 实拍 |
| `evaluate.py` | 测试集推理与指标 |
| `reconstruct_real.py` | 实拍推理、checkpoint 加载 |
| `da_vendor/` | 官方 Depth Anything V2（仅把头部改成 metric 的 `sigmoid×max_depth` 并支持坐标 token） |

## 快速开始

```bash
pip install -r requirements.txt

# 1) 把官方权重放到 weights/
#    weights/depth_anything_v2_metric_hypersim_vits.pth

# 2) 数据目录（成对，文件名主干一致）
#    data/train/measurement/*.tif   data/train/depth/*.tif
#    data/val/measurement/*.tif     data/val/depth/*.tif
#    data/real/*.tif                （无真值）
#    深度为米制单通道 TIFF；测量为单通道或 RGB

# 3) 按需修改 settings.py，然后
python train.py
```

每轮产物：

```
output/20260101_120000_000000/
  config.json            本次运行的全部参数
  weight_load.json       每个权重文件的匹配/缺失/形状不符统计
  history.json           每轮 train_loss / test MAE / acc@3%
  mae_m.png train_loss.png
  train_preview/epoch001_step000200_0000_xxx.png
                         训练每 train_save_every 步存档一张当前帧的四联图（同一目录，文件名带轮次与步数）
  checkpoints/epoch_001.pt ...
  test/epoch001/
    metrics.json         MAE、RMSE、abs_rel、δ1-3、acc@3%、分箱
    depth_bins.csv       lower/upper/valid_pixels/pixel_fraction/within_3pct/accuracy
    depth_bins.png
    0000_xxx.png         测量 | 预测 | 真值 | 误差 四联图
    0000_xxx_depth_m.tiff, 0000_xxx.npz（深度 + 真值 + 几何）
  real/epoch001/         实拍重建（无真值，三联图）
```

## 模型大小与速度（settings.py）

四组参数可以独立调，**都会改变参数量，也不再与官方权重逐张量对齐**；训练时按"同名且同形状"加载，形状变了的层重新初始化，其余照常加载。启动时会打印参数量、每帧块数、DA 输入尺寸和相对代价，并写入 `model_size.json`。

| 参数 | 默认 | 作用 |
|---|---|---|
| `encoder` | `vits` | 编码器规模：vits 24.8M / vitb 97.5M / vitl 335.3M |
| `dpt_features` | `64` | DPT 融合宽度（官方 vits=64、vitb=128、vitl=256） |
| `dpt_out_channels` | `[48,96,192,384]` | 四级投影宽度，长度必须为 4 |
| `da_input_scale` | `1.0` | <1 时把每块缩小后再送 DA，深度再插值回原尺寸 |
| `fusion_channels` / `fusion_factor` | `16` / `4` | 融合头的宽度与工作尺度 |
| `checkpoint_tiles` | `True` | 反向重算块激活，省显存但慢约 30% |
| `train_save_every` | `200` | 每 N 个训练步存一张当前帧的重建四联图（只写 PNG，0 = 关闭） |
| `cudnn_benchmark` | `True` | 固定块尺寸下让 cuDNN 自动调优 |
| `profile_stages` | `False` | 每个日志行附带 data / fwd / bwd / opt 的分项耗时 |

### 实测（CPU，单块 518²，ViT-S，3 次平均）

| 配置 | 参数量 | DA 输入 | 每块耗时 | 相对 |
|---|---:|---:|---:|---:|
| 默认 | 24.94 M | 518 | 351 ms | 1.00× |
| `dpt_features=32`，`out=[24,48,96,192]` | 22.96 M | 518 | 312 ms | 0.89× |
| `da_input_scale=0.5` | 24.94 M | 252 | 59 ms | **0.17×** |
| 两者同时 | 22.96 M | 252 | 51 ms | **0.14×** |

一帧 96 块（`tile_overlap=28`）：默认约 34 s/帧，`da_input_scale=0.5` 约 7 s/帧（CPU 实测，GPU 上比例相同）。
重叠让块数从 88 增到 96、但把填充从 472×202 降到 80×104，净计算量只多 9%。

整帧各阶段实测（CPU，3672×5496，88 块（无重叠）与 96 块（28 px 重叠），`tile_chunk=4`）：

| 阶段 | scale 1.0 | scale 0.5 |
|---|---:|---:|
| pad + split + 坐标 | < 0.1 s | < 0.1 s |
| **块前向（88 块，无重叠）** | **37.9 s** | **6.5 s** |
| 块前向（96 块，28 px 重叠） | 42 s | 7.1 s |
| 羽化回拼（fold + 除法） | 0.10 s | 0.11 s |
| stitch | 0.03 s | 0.02 s |
| fusion（1/4） | 0.24 s | 0.33 s |

也就是说缩小输入确实让块前向快了约 5.8 倍；如果实测总时长没有相应下降，瓶颈在别处（最常见是每轮评估/导出、数据读取，或 `checkpoint_tiles` 的反向重算）。用 `profile_stages=True` 和每轮结束的 train/eval/real 分项时间定位。

**结论：`da_input_scale` 是唯一能带来量级变化旋钮**，因为它直接减少 ViT 的 token 数（518→252 是 3.8× 更少 token，约 6× 更快）；DPT 宽度只影响解码器，约 10%。代价是深度细节受限于 DA 看到的实际分辨率，推荐从 `0.7` 试起。

### 部分加载的行为（以 vits 官方权重为例）

| `dpt_features` / `out_channels` | 加载成功 | 形状不符（重新初始化） | 参数量 |
|---|---:|---:|---:|
| 64 / [48,96,192,384]（官方） | 239 | 0 | 24.94 M |
| 32 / [24,48,96,192] | 178 | 61 | 22.96 M |
| 48 / [32,64,128,256] | 178 | 61 | 23.58 M |

178 个编码器张量全部加载；61 个 DPT 头张量因为形状变化被跳过。`weight_load.json` 会逐个列出 `loaded / missing / unexpected / shape_mismatch`。

## 显存与速度

- 每帧 96 块（重叠 28），`tile_chunk` 控制一次前向几块；`checkpoint_tiles=True` 在反向时重算块激活，峰值只保留约一个块的激活。
- 拼接后的整图张量：3672×5496 float32 ≈ 80 MB；融合在 1/4 尺度，激活约 3×20M 元素。
- 参考：ViT-S 单块 518² 约 24 GFLOPs，96 块 ≈ 2.3 TFLOPs/帧（前向）。
- 显存不足时依次调小 `tile_chunk`、`fusion_channels`，或把 `fusion_factor` 调大。

## 与 My_code_12 的其它差异

| | My_code_12 | My_code_13 |
|---|---|---|
| 采样 | `sampling.fixed_coords` 交错相位 | `tiles.split_tiles` 连续分块 |
| 坐标 | 可选，默认关闭 | **默认开启**（全局归一化坐标） |
| 融合 | `FrameRefiner`，默认关闭 | `TileFusion`，默认开启（零初始化） |
| 损失 | L1 + 0.1 edge | L1 + 0.1 edge + 可选多尺度 |
| 每轮实拍 | `real_each_epoch=False` | **默认 True** |
| 可学习掩码 | 有（pair swap） | 无（连续分块不需要） |

## 测试

```bash
python -m unittest discover -s tests
```

`tests/test_tiles.py` 校验 3672×5496 的 8×12 重叠分块、羽化权重和为 1、无损回拼、坐标全局性；
`tests/test_pipeline.py` 用 42×42 的小块和随机权重跑一遍前向、反向、坐标敏感性与统计。

## 运行环境约束

代码不依赖 Triton：没有 `torch.compile` / Inductor 路径，也不调用任何自定义 kernel。
如果环境里没有 Triton，`pip install torch` 的 CUDA 轮子仍可正常运行；只有在你主动使用
`torch.compile` 时才需要它，而本仓库不使用。

`attention_backend` 支持两种实现：

- `sdpa`（默认）：走 `torch.nn.functional.scaled_dot_product_attention`，不需要 Triton；
- `original`：纯 `einsum`/`softmax` 实现，任何环境都能跑，用于排查数值差异。

## 已知边界

- 块边界仍可能有轻微台阶；`TileFusion` 的拼缝通道用于抑制，但没有显式重叠融合。
- 深度方向仍是"单模型单帧"，不是多深度层；深度范围由 `depth_min/depth_max` 与 `metric_max_depth` 决定。
- `expected_hw` 与测试/实拍的原生分辨率必须一致，否则训练与推理的物体尺度不同。
