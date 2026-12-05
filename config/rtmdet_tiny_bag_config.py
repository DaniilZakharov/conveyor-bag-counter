# MMDetection 3.x Configuration for Industrial Conveyor Bag Detection
# Model: RTMDet-tiny (single-class: bag)

_base_ = "mmdet::_base_/default_runtime.py"
default_scope = "mmdet"

# Model settings
model = {
    "type": "RTMDet",
    "data_preprocessor": {
        "type": "DetDataPreprocessor",
        "mean": [103.53, 116.28, 123.675],
        "std": [57.375, 57.12, 58.395],
        "bgr_to_rgb": False,
        "batch_augments": None,
    },
    "backbone": {
        "type": "CSPNeXt",
        "arch": "P5",
        "expand_ratio": 0.5,
        "deepen_factor": 0.167,
        "widen_factor": 0.375,
        "channel_attention": True,
        "norm_cfg": {"type": "BN"},
        "act_cfg": {"type": "SiLU", "inplace": True},
        "init_cfg": {
            "type": "Pretrained",
            "prefix": "backbone.",
            "checkpoint": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/cspnext-tiny_imagenet_600e.pth",
        },
    },
    "neck": {
        "type": "CSPNeXtPAFPN",
        "in_channels": [96, 192, 384],
        "out_channels": 96,
        "num_csp_blocks": 1,
        "expand_ratio": 0.5,
        "norm_cfg": {"type": "BN"},
        "act_cfg": {"type": "SiLU", "inplace": True},
    },
    "bbox_head": {
        "type": "RTMDetSepBNHead",
        "num_classes": 1,  # Single class: bag
        "in_channels": 96,
        "stacked_convs": 2,
        "feat_channels": 96,
        "anchor_generator": {"type": "MlvlPointGenerator", "offset": 0, "strides": [8, 16, 32]},
        "bbox_coder": {"type": "DistancePointBBoxCoder"},
        "loss_cls": {
            "type": "QualityFocalLoss",
            "use_sigmoid": True,
            "beta": 2.0,
            "loss_weight": 1.0,
        },
        "loss_bbox": {"type": "GIoULoss", "loss_weight": 2.0},
        "with_objectness": False,
        "exp_on_reg": False,
        "share_conv": True,
        "pred_kernel_size": 1,
        "norm_cfg": {"type": "BN"},
        "act_cfg": {"type": "SiLU", "inplace": True},
    },
    "train_cfg": {
        "assigner": {"type": "DynamicSoftLabelAssigner", "topk": 13},
        "allowed_border": -1,
        "pos_weight": -1,
        "debug": False,
    },
    "test_cfg": {
        "nms_pre": 1000,
        "min_bbox_size": 0,
        "score_thr": 0.05,
        "nms": {"type": "nms", "iou_threshold": 0.35},
        "max_per_img": 100,
    },
}

# Dataset settings (ADR-006 temporal split: train 0..418s, val 422..600s)
dataset_type = "CocoDataset"
data_root = "data/dataset/"
classes = ("bag",)
metainfo = {"classes": classes, "palette": [(220, 20, 60)]}

train_pipeline = [
    {"type": "LoadImageFromFile", "backend_args": None},
    {"type": "LoadAnnotations", "with_bbox": True},
    {"type": "RandomResize", "scale": (640, 640), "ratio_range": (0.75, 1.0), "keep_ratio": True},
    {"type": "Pad", "size": (640, 640), "pad_val": {"img": (114, 114, 114)}},
    {"type": "YOLOXHSVRandomAug"},
    {"type": "RandomFlip", "prob": 0.5},
    {"type": "PackDetInputs"},
]

val_pipeline = [
    {"type": "LoadImageFromFile", "backend_args": None},
    {"type": "Resize", "scale": (640, 640), "keep_ratio": True},
    {"type": "Pad", "size": (640, 640), "pad_val": {"img": (114, 114, 114)}},
    {"type": "LoadAnnotations", "with_bbox": True},
    {
        "type": "PackDetInputs",
        "meta_keys": ("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    },
]

test_pipeline = [
    {"type": "LoadImageFromFile", "backend_args": None},
    {"type": "Resize", "scale": (640, 640), "keep_ratio": True},
    {"type": "Pad", "size": (640, 640), "pad_val": {"img": (114, 114, 114)}},
    {
        "type": "PackDetInputs",
        "meta_keys": ("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    },
]

train_dataloader = {
    "batch_size": 8,
    "num_workers": 0,
    "persistent_workers": False,
    "sampler": {"type": "DefaultSampler", "shuffle": True},
    "batch_sampler": None,
    "dataset": {
        "type": dataset_type,
        "data_root": data_root,
        "metainfo": metainfo,
        "ann_file": "annotations/train_clean.json",
        "data_prefix": {"img": "images/train/"},
        # Retain curated empty hard-negative frames so the detector suppresses belt glare.
        "filter_cfg": {"filter_empty_gt": False, "min_size": 8},
        "pipeline": train_pipeline,
    },
}

val_dataloader = {
    "batch_size": 8,
    "num_workers": 0,
    "persistent_workers": False,
    "drop_last": False,
    "sampler": {"type": "DefaultSampler", "shuffle": False},
    "dataset": {
        "type": dataset_type,
        "data_root": data_root,
        "metainfo": metainfo,
        "ann_file": "annotations/val_clean.json",
        "data_prefix": {"img": "images/val/"},
        "test_mode": True,
        "pipeline": val_pipeline,
    },
}

test_dataloader = val_dataloader

val_evaluator = {
    "type": "CocoMetric",
    "ann_file": data_root + "annotations/val_clean.json",
    "metric": "bbox",
    "format_only": False,
}

test_evaluator = val_evaluator

# Fine-tuning schedule from COCO-pretrained RTMDet-tiny weights
load_from = "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth"

max_epochs = 60
train_cfg = {"type": "EpochBasedTrainLoop", "max_epochs": max_epochs, "val_interval": 5}
val_cfg = {"type": "ValLoop"}
test_cfg = {"type": "TestLoop"}

optim_wrapper = {
    "type": "AmpOptimWrapper",
    "optimizer": {"type": "AdamW", "lr": 0.001, "weight_decay": 0.05},
    "paramwise_cfg": {"norm_decay_mult": 0, "bias_decay_mult": 0, "bypass_duplicate": True},
    "clip_grad": {"max_norm": 10.0, "norm_type": 2},
}

param_scheduler = [
    {"type": "LinearLR", "start_factor": 1e-4, "by_epoch": True, "begin": 0, "end": 5},
    {
        "type": "CosineAnnealingLR",
        "eta_min": 5e-5,
        "begin": 5,
        "end": max_epochs,
        "T_max": max_epochs - 5,
        "by_epoch": True,
        "convert_to_iter_based": True,
    },
]

default_hooks = {
    "timer": {"type": "IterTimerHook"},
    "logger": {"type": "LoggerHook", "interval": 10},
    "param_scheduler": {"type": "ParamSchedulerHook"},
    "checkpoint": {
        "type": "CheckpointHook",
        "interval": 10,
        "max_keep_ckpts": 2,
        "save_best": "coco/bbox_mAP_50",
        "rule": "greater",
    },
    "sampler_seed": {"type": "DistSamplerSeedHook"},
}

randomness = {"seed": 42, "deterministic": False}
work_dir = "work_dirs/rtmdet_tiny_bag"
