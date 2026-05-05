"""
=============================================================================
losses.py — Các hàm loss cho bài toán phân đoạn ảnh
=============================================================================

Module này cài đặt các hàm loss phổ biến trong phân đoạn ảnh:

1. BCEWithLogitsLoss     : Binary Cross-Entropy (bài báo gốc dùng hàm này)
2. DiceLoss              : Dice Coefficient Loss (phổ biến cho medical imaging)
3. BCEDiceLoss           : Kết hợp BCE + Dice (thường cho kết quả tốt nhất)
4. WeightedBCELoss       : BCE có trọng số pixel (theo bài báo gốc U-Net)

Tham khảo bài báo (mục 2 — Training):
    "We use the cross entropy loss function combined with the soft-max...
    ...the weight map w(x) for each ground truth segmentation."
    
    Hàm loss theo bài báo:
        E = - Σ_x { w(x) · log( p_{l(x)}(x) ) }
    
    Trong đó:
        w(x) = wc(x) + w0 · exp( -(d1(x) + d2(x))^2 / (2σ^2) )
        
        wc(x): trọng số cân bằng tần suất lớp
        d1(x): khoảng cách từ x đến cell gần nhất
        d2(x): khoảng cách từ x đến cell gần thứ hai
        w0=10, σ=5 (theo bài báo)
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


# =============================================================================
# 1. DICE LOSS
# =============================================================================

class DiceLoss(nn.Module):
    """
    Dice Loss cho phân đoạn nhị phân.

    Dice Coefficient đo mức độ chồng lấp giữa prediction và ground truth:
        Dice = 2 |A ∩ B| / (|A| + |B|)
        DiceLoss = 1 - Dice

    Ưu điểm:
        - Không bị ảnh hưởng bởi mất cân bằng lớp (imbalanced classes)
        - Rất phổ biến trong phân đoạn ảnh y tế
        - Trực tiếp tối ưu hoá chỉ số đánh giá (Dice Score)

    Args:
        smooth (float): Hệ số làm mịn để tránh chia cho 0
                        (thường là 1.0 hoặc 1e-6)
    """

    def __init__(self, smooth: float = 1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  (Tensor): Output thô của mạng, shape [B, 1, H, W], chưa qua Sigmoid
            targets (Tensor): Nhãn ground truth, shape [B, 1, H, W], giá trị {0, 1}
        Returns:
            Tensor: Giá trị Dice Loss (scalar)
        """
        # Áp dụng Sigmoid để chuyển logit thành xác suất [0, 1]
        probs = torch.sigmoid(logits)

        # Làm phẳng theo chiều không gian để tính Dice
        # [B, 1, H, W] → [B, H*W]
        probs   = probs.view(probs.shape[0], -1)
        targets = targets.view(targets.shape[0], -1)

        # Tính phần giao (intersection): Σ (pred × target)
        intersection = (probs * targets).sum(dim=1)

        # Tính Dice Coefficient cho từng ảnh trong batch
        dice = (2.0 * intersection + self.smooth) / \
               (probs.sum(dim=1) + targets.sum(dim=1) + self.smooth)

        # Trả về Dice Loss trung bình của cả batch
        return 1.0 - dice.mean()


# =============================================================================
# 2. BCE + DICE LOSS (KẾT HỢP)
# =============================================================================

class BCEDiceLoss(nn.Module):
    """
    Kết hợp Binary Cross-Entropy và Dice Loss.

    Loss tổng hợp:
        L = α · BCE + (1-α) · Dice

    Ưu điểm kết hợp:
        - BCE giúp học tốt ở pixel level (gradient ổn định)
        - Dice giúp tối ưu hoá trực tiếp chỉ số overlap
        - Kết hợp thường cho kết quả tốt hơn từng loại riêng lẻ

    Args:
        bce_weight (float): Trọng số cho BCE loss (default=0.5)
                            Dice weight = 1 - bce_weight
    """

    def __init__(self, bce_weight: float = 0.5):
        super(BCEDiceLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = 1.0 - bce_weight

        # BCEWithLogitsLoss: BCE kết hợp Sigmoid, ổn định số học hơn
        # (BCE + Sigmoid riêng lẻ dễ bị underflow/overflow)
        self.bce  = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  (Tensor): shape [B, 1, H, W]
            targets (Tensor): shape [B, 1, H, W], values in {0, 1}
        Returns:
            Tensor: Tổng loss (scalar)
        """
        bce_loss  = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss

        return total_loss


# =============================================================================
# 3. WEIGHTED BCE LOSS (THEO BÀI BÁO GỐC U-NET)
# =============================================================================

class WeightedBCELoss(nn.Module):
    """
    Weighted Binary Cross-Entropy Loss theo bài báo U-Net.

    Theo bài báo (mục 2 — Training):
        Mỗi pixel được gán một trọng số w(x) để:
          a) Cân bằng tần suất xuất hiện của các lớp (wc)
          b) Phạt nặng hơn ở các vùng biên giữa các tế bào (Gaussian decay)

    Công thức:
        E = - Σ_x { w(x) · [y·log(p) + (1-y)·log(1-p)] }

    Lưu ý: Hàm này yêu cầu truyền vào weight map đã tính sẵn.
    Xem hàm `compute_weight_map()` bên dưới.
    """

    def __init__(self):
        super(WeightedBCELoss, self).__init__()

        # reduction='none': tính loss từng pixel, chưa reduce
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self,
                logits: torch.Tensor,
                targets: torch.Tensor,
                weights: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  (Tensor): shape [B, 1, H, W]
            targets (Tensor): shape [B, 1, H, W], values in {0, 1}
            weights (Tensor): shape [B, 1, H, W], giá trị trọng số mỗi pixel
        Returns:
            Tensor: Weighted loss (scalar)
        """
        # Tính BCE loss từng pixel [B, 1, H, W]
        pixel_loss = self.bce(logits, targets)

        # Nhân trọng số theo từng pixel
        weighted_loss = pixel_loss * weights

        # Trung bình trên toàn batch
        return weighted_loss.mean()


# =============================================================================
# HÀM TÍNH WEIGHT MAP (THEO BÀI BÁO)
# =============================================================================

def compute_weight_map(mask: np.ndarray,
                       w0: float = 10.0,
                       sigma: float = 5.0) -> np.ndarray:
    """
    Tính weight map theo công thức trong bài báo U-Net.

    Công thức (bài báo, mục 2):
        w(x) = wc(x) + w0 · exp( -(d1(x) + d2(x))^2 / (2σ^2) )

    Trong đó:
        wc(x) : Trọng số cân bằng tần suất lớp (class frequency balancing)
                Pixel thuộc lớp ít phổ biến hơn được gán trọng số cao hơn
        d1(x) : Khoảng cách Euclidean từ pixel x đến border của cell gần nhất
        d2(x) : Khoảng cách Euclidean từ pixel x đến border của cell gần thứ hai
        w0=10, σ=5 theo bài báo

    Mục đích:
        Các pixel ở ranh giới giữa hai cell sát nhau sẽ có trọng số cao →
        mạng bị phạt nặng nếu sai ở vùng đó → học được ranh giới tốt hơn.

    Args:
        mask  (np.ndarray): Mask nhị phân, shape [H, W], dtype uint8, values {0, 255}
        w0    (float):      Hệ số khuếch đại (theo bài báo: 10)
        sigma (float):      Độ rộng Gaussian (theo bài báo: 5 pixels)

    Returns:
        weight_map (np.ndarray): shape [H, W], dtype float32
    """
    # ------------------------------------------------------------------ #
    # BƯỚC 1: TÍNH WC — TRỌNG SỐ CÂN BẰNG LỚP
    # ------------------------------------------------------------------ #
    # Đếm tần suất từng pixel class
    unique_vals, counts = np.unique(mask, return_counts=True)
    freqs = counts / mask.size  # Tần suất tương đối

    # Lớp nào xuất hiện ít hơn → trọng số cao hơn
    max_freq = freqs.max()
    class_weights = {val: max_freq / freq
                     for val, freq in zip(unique_vals, freqs)}

    # Tạo ma trận wc, mỗi pixel được gán trọng số theo lớp của nó
    wc = np.zeros_like(mask, dtype=np.float32)
    for val, weight in class_weights.items():
        wc[mask == val] = weight

    # ------------------------------------------------------------------ #
    # BƯỚC 2: TÌM CÁC VÙNG CONNECTED COMPONENTS
    # ------------------------------------------------------------------ #
    # Đảm bảo mask là uint8
    if mask.dtype != np.uint8:
        mask_u8 = mask.astype(np.uint8)
    else:
        mask_u8 = mask

    # Tìm các vùng kết nối (connected components) trong mask
    n_components, labels = cv2.connectedComponents(mask_u8)

    # Lấy ID các vùng, bỏ qua background (label = 0)
    region_ids = list(range(1, n_components))  # Bỏ label 0 (background)

    # ------------------------------------------------------------------ #
    # BƯỚC 3: TÍNH D1, D2 — KHOẢNG CÁCH ĐẾN 2 CELL GẦN NHẤT
    # ------------------------------------------------------------------ #
    w = np.zeros_like(mask, dtype=np.float32)

    if len(region_ids) >= 2:
        # Ma trận khoảng cách: [H, W, n_regions]
        distances = np.zeros((*mask.shape, len(region_ids)), dtype=np.float32)

        for i, region_id in enumerate(region_ids):
            # Tạo mask: pixel KHÔNG thuộc region i → 1, còn lại → 0
            not_region = (labels != region_id).astype(np.uint8)

            # distanceTransform: tính khoảng cách Euclidean mỗi pixel
            # đến pixel=0 gần nhất → khoảng cách đến border của region i
            distances[:, :, i] = cv2.distanceTransform(
                not_region, distanceType=cv2.DIST_L2, maskSize=0
            )

        # Sắp xếp khoảng cách theo từng pixel → lấy 2 nhỏ nhất
        distances = np.sort(distances, axis=2)
        d1 = distances[:, :, 0]  # Khoảng cách đến cell gần nhất
        d2 = distances[:, :, 1]  # Khoảng cách đến cell gần thứ hai

        # Chỉ áp dụng công thức Gaussian tại các pixel background
        background_mask = (labels == 0)
        w = w0 * np.exp(-(d1 + d2) ** 2 / (2 * sigma ** 2)) * background_mask

    # ------------------------------------------------------------------ #
    # BƯỚC 4: TỔNG HỢP WEIGHT MAP
    # ------------------------------------------------------------------ #
    weight_map = wc + w  # Kết hợp class weight và border weight

    return weight_map.astype(np.float32)


# =============================================================================
# KIỂM TRA NHANH
# =============================================================================
if __name__ == '__main__':
    print("=== Kiểm tra các loss functions ===\n")

    B, C, H, W = 2, 1, 256, 256

    # Tạo dữ liệu giả
    logits  = torch.randn(B, C, H, W)
    targets = (torch.rand(B, C, H, W) > 0.5).float()

    # Test DiceLoss
    dice_loss = DiceLoss()
    loss_d = dice_loss(logits, targets)
    print(f"DiceLoss:    {loss_d.item():.4f}")

    # Test BCEDiceLoss
    bce_dice = BCEDiceLoss(bce_weight=0.5)
    loss_bd = bce_dice(logits, targets)
    print(f"BCEDiceLoss: {loss_bd.item():.4f}")

    # Test WeightedBCELoss
    weights = torch.ones(B, C, H, W)  # Trọng số đồng đều
    weighted_bce = WeightedBCELoss()
    loss_w = weighted_bce(logits, targets, weights)
    print(f"WeightedBCE: {loss_w.item():.4f}")

    print("\n=== Kiểm tra Weight Map ===")
    # Tạo mask giả với 2 cell
    dummy_mask = np.zeros((256, 256), dtype=np.uint8)
    dummy_mask[60:100, 60:100] = 255   # Cell 1
    dummy_mask[150:200, 150:200] = 255 # Cell 2

    wmap = compute_weight_map(dummy_mask, w0=10.0, sigma=5.0)
    print(f"Weight map: shape={wmap.shape}, min={wmap.min():.3f}, max={wmap.max():.3f}")
