# MMDetection 3.x Configuration for Industrial Conveyor Bag Detection
# Model: RTMDet-tiny (single-class: bag)

_base_ = "mmdet::_base_/default_runtime.py"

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
        "nms": {"type": "nms", "iou_threshold": 0.45},
        "max_per_img": 100,
    },
}

# Dataset settings
dataset_type = "CocoDataset"
classes = ("bag",)
metainfo = {"classes": classes, "palette": [(220, 20, 60)]}

test_pipeline = [
    {"type": "LoadImageFromFile", "backend_args": None},
    {"type": "Resize", "scale": (640, 640), "keep_ratio": True},
    {"type": "Pad", "size": (640, 640), "pad_val": {"img": (114, 114, 114)}},
    {
        "type": "PackDetInputs",
        "meta_keys": ("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    },
]
