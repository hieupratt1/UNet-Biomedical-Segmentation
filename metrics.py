"""
=============================================================================
metrics.py — Các độ đo đánh giá cho bài toán phân đoạn ảnh
=============================================================================

Các metric được cài đặt:
    1. pixel_accuracy    : Độ chính xác ở mức pixel
    2. dice_score        : Dice Similarity Coefficient (F1 Score)
    3. iou_score         : Intersection over Union (Jaccard Index)
    4. precision_recall  : Precision và Recall
    5. evaluate_model    : Đánh giá toàn bộ model trên một DataLoader

Giải thích ký hiệu:
    TP = True  Positive  (pixel dự đoán = 1, thực tế = 1)
    TN = True  Negative  (pixel dự đoán = 0, thực tế = 0)
    FP = False Positive  (pixel dự đoán = 1, thực tế = 0)
    FN = False Negative  (pixel dự đoán = 0, thực tế = 1)
=============================================================================
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple


# =============================================================================
# CÁC HÀM METRIC ĐƠN LẺ
# =============================================================================

def pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Tính Pixel Accuracy — tỉ lệ pixel được phân loại đúng.

    Công thức:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)

    Args:
        preds   (Tensor): Nhãn dự đoán nhị phân {0, 1}, shape [B, 1, H, W]
        targets (Tensor): Nhãn thực tế nhị phân {0, 1}, shape [B, 1, H, W]
    Returns:
        float: Pixel accuracy trong khoảng [0, 1]
    """
    # So sánh element-wise: đúng → 1, sai → 0
    correct = (preds == targets).float()
    return correct.mean().item()


def dice_score(preds: torch.Tensor, targets: torch.Tensor,
               smooth: float = 1.0) -> float:
    """
    Tính Dice Similarity Coefficient (DSC) — còn gọi là F1 Score.

    Công thức:
        Dice = 2 · TP / (2·TP + FP + FN)
             = 2|A ∩ B| / (|A| + |B|)

    Giá trị: [0, 1], càng cao càng tốt (1 là hoàn hảo).

    Args:
        preds   (Tensor): Nhãn dự đoán nhị phân {0, 1}, shape [B, 1, H, W]
        targets (Tensor): Nhãn thực tế, shape [B, 1, H, W]
        smooth  (float):  Hệ số làm mịn tránh chia 0
    Returns:
        float: Dice score trong khoảng [0, 1]
    """
    # Làm phẳng để tính
    preds_flat   = preds.view(preds.shape[0], -1).float()
    targets_flat = targets.view(targets.shape[0], -1).float()

    # Phần giao (intersection)
    intersection = (preds_flat * targets_flat).sum(dim=1)

    # Dice coefficient mỗi ảnh trong batch
    dice = (2.0 * intersection + smooth) / \
           (preds_flat.sum(dim=1) + targets_flat.sum(dim=1) + smooth)

    # Trung bình batch
    return dice.mean().item()


def iou_score(preds: torch.Tensor, targets: torch.Tensor,
              smooth: float = 1.0) -> float:
    """
    Tính IoU (Intersection over Union) — còn gọi là Jaccard Index.

    Công thức:
        IoU = TP / (TP + FP + FN)
            = |A ∩ B| / |A ∪ B|

    Giá trị: [0, 1], càng cao càng tốt.
    Mối quan hệ với Dice: Dice = 2·IoU / (1 + IoU)

    Args:
        preds   (Tensor): Nhãn dự đoán nhị phân, shape [B, 1, H, W]
        targets (Tensor): Nhãn thực tế, shape [B, 1, H, W]
        smooth  (float):  Hệ số làm mịn
    Returns:
        float: IoU score trong khoảng [0, 1]
    """
    preds_flat   = preds.view(preds.shape[0], -1).float()
    targets_flat = targets.view(targets.shape[0], -1).float()

    # Phần giao
    intersection = (preds_flat * targets_flat).sum(dim=1)

    # Phần hợp = |A| + |B| - |A ∩ B|
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou.mean().item()


def precision_recall(preds: torch.Tensor,
                     targets: torch.Tensor) -> Tuple[float, float]:
    """
    Tính Precision và Recall.

    Precision = TP / (TP + FP)   — Trong số dự đoán dương, bao nhiêu đúng?
    Recall    = TP / (TP + FN)   — Trong số thực tế dương, bao nhiêu được tìm thấy?

    Args:
        preds   (Tensor): Nhãn dự đoán nhị phân {0, 1}
        targets (Tensor): Nhãn thực tế {0, 1}
    Returns:
        Tuple[float, float]: (precision, recall)
    """
    preds_flat   = preds.view(-1).float()
    targets_flat = targets.view(-1).float()

    TP = (preds_flat * targets_flat).sum().item()               # Đoán 1, thực tế 1
    FP = (preds_flat * (1 - targets_flat)).sum().item()         # Đoán 1, thực tế 0
    FN = ((1 - preds_flat) * targets_flat).sum().item()         # Đoán 0, thực tế 1

    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)

    return precision, recall


# =============================================================================
# HÀM ĐÁNH GIÁ TOÀN BỘ MODEL
# =============================================================================

def evaluate_model(model: nn.Module,
                   dataloader: torch.utils.data.DataLoader,
                   device: torch.device,
                   threshold: float = 0.5) -> Dict[str, float]:
    """
    Đánh giá model trên một DataLoader và trả về tất cả các metric.

    Args:
        model      (nn.Module):   Model U-Net đã huấn luyện
        dataloader (DataLoader):  DataLoader của tập cần đánh giá
        device     (torch.device): CPU hay CUDA
        threshold  (float):       Ngưỡng để binarize logits về {0, 1}
                                  (Sigmoid(logit) > threshold → dự đoán = 1)
    Returns:
        Dict[str, float]: Dictionary chứa các metric:
            - 'pixel_acc': Pixel accuracy
            - 'dice':      Dice score
            - 'iou':       IoU score
            - 'precision': Precision
            - 'recall':    Recall
    """
    model.eval()  # Chuyển sang chế độ đánh giá (tắt dropout, BatchNorm dùng running stats)

    # Khởi tạo bộ đếm tích luỹ
    total_pixel_acc = 0.0
    total_dice      = 0.0
    total_iou       = 0.0
    total_precision = 0.0
    total_recall    = 0.0
    n_batches       = 0

    with torch.no_grad():  # Không tính gradient để tiết kiệm bộ nhớ
        for images, masks in dataloader:
            # Chuyển dữ liệu sang device
            images = images.to(device)
            masks  = masks.to(device)

            # Forward pass: lấy logit từ model
            logits = model(images)

            # Binarize: logit → [0, 1] → {0, 1}
            # Sigmoid chuyển về [0, 1], so sánh với ngưỡng
            preds = (torch.sigmoid(logits) > threshold).float()

            # Tích luỹ các metric
            total_pixel_acc += pixel_accuracy(preds, masks)
            total_dice      += dice_score(preds, masks)
            total_iou       += iou_score(preds, masks)
            prec, rec        = precision_recall(preds, masks)
            total_precision += prec
            total_recall    += rec
            n_batches       += 1

    # Tính trung bình qua tất cả batch
    results = {
        'pixel_acc': total_pixel_acc / n_batches,
        'dice':      total_dice      / n_batches,
        'iou':       total_iou       / n_batches,
        'precision': total_precision / n_batches,
        'recall':    total_recall    / n_batches,
    }

    return results


# =============================================================================
# KIỂM TRA NHANH
# =============================================================================
if __name__ == '__main__':
    print("=== Kiểm tra các metric ===\n")

    B, C, H, W = 4, 1, 256, 256

    # Giả lập dự đoán hoàn hảo
    targets = (torch.rand(B, C, H, W) > 0.5).float()
    preds_perfect = targets.clone()

    print("--- Dự đoán HOÀN HẢO ---")
    print(f"Pixel Accuracy: {pixel_accuracy(preds_perfect, targets):.4f}   (kỳ vọng: 1.0)")
    print(f"Dice Score:     {dice_score(preds_perfect, targets):.4f}       (kỳ vọng: 1.0)")
    print(f"IoU Score:      {iou_score(preds_perfect, targets):.4f}        (kỳ vọng: 1.0)")
    prec, rec = precision_recall(preds_perfect, targets)
    print(f"Precision:      {prec:.4f}   Recall: {rec:.4f}                 (kỳ vọng: 1.0)")

    print("\n--- Dự đoán NGẪU NHIÊN ---")
    preds_random = (torch.rand(B, C, H, W) > 0.5).float()
    print(f"Pixel Accuracy: {pixel_accuracy(preds_random, targets):.4f}   (kỳ vọng: ~0.5)")
    print(f"Dice Score:     {dice_score(preds_random, targets):.4f}       (kỳ vọng: ~0.5)")
    print(f"IoU Score:      {iou_score(preds_random, targets):.4f}        (kỳ vọng: ~0.33)")
