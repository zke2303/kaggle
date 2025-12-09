
import sys
import os

# Force import from local directory
sys.path.insert(0, os.getcwd())

import ultralytics
print(f"Importing ultralytics from: {ultralytics.__file__}")

import torch
from ultralytics.utils.metrics import bbox_iou

def test_wiou():
    box1 = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
    box2 = torch.tensor([[15, 15, 55, 55]], dtype=torch.float32)

    # IoU
    iou = bbox_iou(box1, box2, xywh=False)
    print(f"IoU: {iou.item()}")

    # CIoU
    ciou = bbox_iou(box1, box2, xywh=False, CIoU=True)
    print(f"CIoU: {ciou.item()}")

    # WIoU
    wiou = bbox_iou(box1, box2, xywh=False, WIoU=True)
    print(f"WIoU: {wiou.item()}")

    assert wiou.item() != ciou.item(), "WIoU should be different from CIoU"
    assert wiou.item() != iou.item(), "WIoU should be different from IoU"
    print("Verification passed!")

if __name__ == "__main__":
    test_wiou()
