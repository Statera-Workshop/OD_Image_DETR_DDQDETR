"""MMDetection 3.x: fine-tune a config on FL36 with every num_classes -> 36, FL36 COCO json, epochs/milestones
rescaled, load_from the official COCO checkpoint; final test writes <work_dir>/dets.bbox.json."""
import os, sys
from mmengine.config import Config, ConfigDict
from mmengine.runner import Runner
cfg_file, work, ckpt = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.getcwd())   # custom_imports (projects.CO-DETR) resolve from the mmdetection root
EP, SEED = int(os.environ["MAX_EP"]), int(os.environ.get("SEED", 0))
sys.path.insert(0, os.environ["BASE"]); from common.config import FL36_CLASSES
cfg = Config.fromfile(cfg_file)
FL, CJ = os.environ["FL36"], os.environ["COCOJ"]
def walk(n):
    if isinstance(n, dict):
        if "num_classes" in n: n["num_classes"] = 36
        if str(n.get("type", "")).endswith("CocoDataset"):
            test = "test" in str(n.get("ann_file", "")) or "val" in str(n.get("ann_file", ""))
            n.update(data_root="", ann_file=f"{CJ}/{'test' if test else 'trainval'}.json",
                     data_prefix=dict(img=f"{FL}/JPEGImages/"), metainfo=dict(classes=FL36_CLASSES))
        for v in n.values(): walk(v)
    elif isinstance(n, list):
        for v in n: walk(v)
for k in ("model", "train_dataloader", "val_dataloader", "test_dataloader"): walk(cfg[k])
for k in ("val_evaluator", "test_evaluator"):
    cfg[k].ann_file = f"{CJ}/test.json"
cfg.test_evaluator.outfile_prefix = f"{work}/dets"
old = cfg.train_cfg.max_epochs; cfg.train_cfg.max_epochs = EP; cfg.train_cfg.val_interval = EP
for s in cfg.param_scheduler if isinstance(cfg.param_scheduler, list) else [cfg.param_scheduler]:
    if "milestones" in s: s.milestones = [max(1, round(m / old * EP)) for m in s.milestones]
    if s.get("end", 0) > 1000: continue
    if "end" in s and s.get("by_epoch", True): s.end = EP
cfg.default_hooks.checkpoint.interval = EP
cfg.load_from = ckpt; cfg.work_dir = work; cfg.randomness = dict(seed=SEED)
cfg.train_dataloader.batch_size = 2
runner = Runner.from_cfg(cfg); runner.train(); runner.test()
