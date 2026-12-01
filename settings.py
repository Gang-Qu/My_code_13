"""Run-time settings. Every key is also written into the run directory.

Change this file, then `python train.py`. The same dictionary flows into
evaluate.py and reconstruct_real.py so metrics and exports stay comparable
across epochs.
"""
SETTINGS = dict(
    # ------------------------------------------------------------------ data
    train_y='data/train/measurement', train_depth='data/train/depth',
    val_y='data/val/measurement', val_depth='data/val/depth',
    real_dir='data/real', output='output',
    expected_hw=[3672, 5496],          # H,W; None keeps the native frame size
    center_crop_hw=None,               # H,W after resizing; None keeps the full frame
    # --------------------------------------------------------------- tiling
    tile_size=518,                     # 37x14; must stay a multiple of 14
    tile_overlap=28,                   # shared band per side; stride = tile_size - 2*overlap
    tile_chunk=4,                      # tiles per DA forward (raise it: fewer, larger launches)
    checkpoint_tiles=True,             # recompute tile activations in backward
    use_coordinate_prior=True,         # add the frame-level (v,u) encoding to every tile
    use_fusion=True, fusion_channels=16, fusion_factor=4, fusion_use_seam=True,  # seam channel = overlap map
    # ------------------------------------------------------------ radiometry
    black_level=0., white_level=None, gain=1., input_encoding='linear',
    depth_scale=1., depth_min=.5, depth_max=5.,
    min_frame_depth_percent=50.,       # keep frames whose crop has >= this % in-range GT
    # --------------------------------------------------------- model size
    # These widths change the parameter count. They no longer match the official
    # file tensor-by-tensor, so training keeps every tensor whose name *and*
    # shape agree and re-initialises only the resized layers (see weight_load.json).
    encoder='vits',                    # vits (24.8M) / vitb (97.5M) / vitl (335.3M)
    dpt_features=64,                   # DPT fusion width; official vits=64, vitb=128, vitl=256
    dpt_out_channels=[48, 96, 192, 384],   # four projection widths; official vits=[48,96,192,384]
    da_input_scale=1.0,                # <1 runs DA on a smaller tile and upsamples depth back
    # ------------------------------------------------------------------- DA
    load_pretrained=True,              # False = random init (smoke tests only)
    da_model_type='metric',            # 'metric' or 'relative'
    da_weights='weights/depth_anything_v2_metric_hypersim_vits.pth',
    relative_da_weights='weights/depth_anything_v2_vits.pth', lr_calibration=1e-3,
    metric_max_depth=20.,
    checkpoint=None,                   # optional My_code_13 checkpoint (.pt)
    da_weight_priority=True,           # official DA wins over checkpoint DA tensors
    strict_weight_load=False, strict_inference_weights=True,
    freeze_encoder=False, freeze_da=False, attention_backend='sdpa',
    # ------------------------------------------------------------- training
    device='cuda', epochs=20, seed=41,
    cudnn_benchmark=True,              # fixed tile shapes: let cuDNN autotune once
    profile_stages=False,              # print data / forward / backward / optim timings
    lr_encoder=1e-6, lr_decoder=5e-6, lr_extra=1e-5,
    amp=True, amp_dtype='float16',
    depth_l1_weight=1., depth_edge_weight=.1, depth_ms_weight=0.,
    # -------------------------------------------------------------- outputs
    train_save_every=200,              # one training-frame PNG into train_preview/ every N steps (0 = off)
    test_export_every=1,               # full-resolution test exports every N epochs
    real_each_epoch=True,              # run data/real after every epoch
    train_log_every=20,
)
