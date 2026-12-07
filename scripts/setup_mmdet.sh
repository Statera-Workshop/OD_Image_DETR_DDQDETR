#!/usr/bin/env bash
# Env detr_mmdet: MMDetection 3.3.0 (DDQ-DETR, Co-DETR project). Prebuilt mmcv 2.1.0 wheel for torch 2.1 / cu121.
set -eo pipefail
source "$(dirname "$0")/paths.sh"
eval "$(conda shell.bash hook)"
conda env list | grep -q "^detr_mmdet " || conda create -y -q -n detr_mmdet python=3.10
conda env config vars set -n detr_mmdet PYTHONNOUSERSITE=1 PHYSICAL_AI_ROOT=$PHYSICAL_AI_ROOT >/dev/null
conda activate detr_mmdet
printf "torch==2.1.2\ntorchvision==0.16.2\nnumpy<2\n" > /tmp/cons_mm.txt
python -m pip install -q torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -q "numpy<2" openmim mmengine==0.10.7 "setuptools<81" -c /tmp/cons_mm.txt
python -m pip install -q mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html -c /tmp/cons_mm.txt
[ -d "$UP/mmdetection" ] || git clone -q -b v3.3.0 https://github.com/open-mmlab/mmdetection "$UP/mmdetection"
git -C "$UP/mmdetection" checkout -q 44ebd17b145c2372c4b700bfb9cb20dbd28ab64a
(cd "$UP/mmdetection" && python -m pip install -q mmdet==3.3.0 -c /tmp/cons_mm.txt && python -m pip install -q fairscale timm -c /tmp/cons_mm.txt)
D=$CKPT/mmdet; mkdir -p $D; M=https://download.openmmlab.com/mmdetection/v3.0
[ -s $D/ddq_r50_4scale_12e.pth ] || wget -q -O $D/ddq_r50_4scale_12e.pth $M/ddq/ddq-detr-4scale_r50_8xb2-12e_coco/ddq-detr-4scale_r50_8xb2-12e_coco_20230809_170711-42528127.pth
[ -s $D/co_dino_5scale_r50_1x.pth ] || wget -q -O $D/co_dino_5scale_r50_1x.pth $M/codetr/co_dino_5scale_r50_1x_coco-7481f903.pth
(cd $D && sha256sum *.pth > SHA256SUMS)
python -c "import mmdet,mmcv,torch;from mmcv.ops import MultiScaleDeformableAttention;print('mmdet',mmdet.__version__,'mmcv',mmcv.__version__,torch.__version__)"
echo "SETUP_MMDET_OK"
