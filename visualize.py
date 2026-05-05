"""
=============================================================================
visualize.py — Công cụ trực quan hoá kết quả phân đoạn U-Net
=============================================================================

Module này cung cấp:
  1. plot_sample()         : Vẽ ảnh gốc + mask thật + mask dự đoán
  2. plot_training_curves(): Vẽ biểu đồ loss và metric theo epoch
  3. plot_predictions()    : Dự đoán và hiển thị nhiều ảnh cùng lúc
  4. save_predictions()    : Lưu ảnh kết quả phân đoạn ra file
=============================================================================
"""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Dict, Optional


# =============================================================================
# VẼ MỘT MẪU ĐƠN LẺ
# =============================================================================

def plot_sample(image: np.ndarray,
                mask_true: np.ndarray,
                mask_pred: np.ndarray,
                title: str = "Kết quả phân đoạn",
                save_path: Optional[str] = None):
    """
    Hiển thị một bộ 3 ảnh: gốc | nhãn thật | nhãn dự đoán.

    Args:
        image     (np.ndarray): Ảnh gốc, shape [H, W] hoặc [H, W, C]
        mask_true (np.ndarray): Mask nhãn thật, shape [H, W]
        mask_pred (np.ndarray): Mask dự đoán, shape [H, W]
        title     (str):        Tiêu đề hình
        save_path (str):        Nếu không None → lưu hình vào file này
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # --- Cột 1: Ảnh gốc ---
    axes[0].imshow(image.squeeze(), cmap='gray')
    axes[0].set_title("Ảnh gốc", fontsize=12)
    axes[0].axis('off')

    # --- Cột 2: Mask nhãn thật (Ground Truth) ---
    axes[1].imshow(mask_true.squeeze(), cmap='gray', vmin=0, vmax=1)
    axes[1].set_title("Nhãn thật (Ground Truth)", fontsize=12)
    axes[1].axis('off')

    # --- Cột 3: Mask dự đoán ---
    axes[2].imshow(mask_pred.squeeze(), cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("Dự đoán (Prediction)", fontsize=12)
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualize] Đã lưu ảnh: {save_path}")

    plt.show()


# =============================================================================
# VẼ BIỂU ĐỒ QUÁ TRÌNH HUẤN LUYỆN
# =============================================================================

def plot_training_curves(history: Dict[str, List[float]],
                         save_path: Optional[str] = None):
    """
    Vẽ biểu đồ loss và metric trong quá trình huấn luyện.

    Args:
        history   (Dict): Lịch sử huấn luyện từ Trainer.fit()
                          Keys: 'train_loss', 'val_loss', 'val_dice', 'val_iou'
        save_path (str):  Nếu không None → lưu hình vào file này
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Lịch sử huấn luyện U-Net", fontsize=14, fontweight='bold')

    # --- Biểu đồ 1: Train & Val Loss ---
    axes[0].plot(epochs, history['train_loss'], 'b-o', markersize=3,
                 label='Train Loss', linewidth=1.5)
    axes[0].plot(epochs, history['val_loss'],   'r-o', markersize=3,
                 label='Val Loss',   linewidth=1.5)
    axes[0].set_title("Loss theo Epoch", fontsize=12)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Đánh dấu epoch có val loss thấp nhất
    best_epoch = np.argmin(history['val_loss']) + 1
    best_loss  = min(history['val_loss'])
    axes[0].axvline(x=best_epoch, color='green', linestyle='--', alpha=0.5,
                    label=f'Best epoch={best_epoch}')
    axes[0].annotate(f'Best: {best_loss:.4f}',
                     xy=(best_epoch, best_loss),
                     xytext=(best_epoch + 1, best_loss + 0.01),
                     fontsize=9, color='green')

    # --- Biểu đồ 2: Dice & IoU Score ---
    axes[1].plot(epochs, history['val_dice'], 'g-s', markersize=3,
                 label='Dice Score', linewidth=1.5)
    axes[1].plot(epochs, history['val_iou'],  'm-^', markersize=3,
                 label='IoU Score',  linewidth=1.5)
    axes[1].set_title("Metric theo Epoch", fontsize=12)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualize] Đã lưu biểu đồ: {save_path}")

    plt.show()


# =============================================================================
# DỰ ĐOÁN VÀ HIỂN THỊ NHIỀU ẢNH
# =============================================================================

def plot_predictions(model: nn.Module,
                     dataloader,
                     device: torch.device,
                     n_samples: int = 4,
                     threshold: float = 0.5,
                     save_path: Optional[str] = None):
    """
    Dự đoán và hiển thị N ảnh từ dataloader.

    Mỗi hàng hiển thị: [Ảnh gốc | Nhãn thật | Dự đoán | Overlay]

    Args:
        model      (nn.Module):  Model U-Net đã huấn luyện
        dataloader:              DataLoader cần visualize
        device:                  GPU/CPU
        n_samples  (int):        Số ảnh cần hiển thị
        threshold  (float):      Ngưỡng binarize dự đoán
        save_path  (str):        Đường dẫn lưu file (tuỳ chọn)
    """
    model.eval()

    # Lấy N ảnh đầu tiên
    images_list = []
    masks_list  = []
    preds_list  = []

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device, dtype=torch.float32)
            masks  = masks.to(device,  dtype=torch.float32)

            logits = model(images)
            preds  = (torch.sigmoid(logits) > threshold).float()

            # Thu thập vào danh sách
            for i in range(images.shape[0]):
                if len(images_list) >= n_samples:
                    break
                images_list.append(images[i].cpu().numpy())
                masks_list.append(masks[i].cpu().numpy())
                preds_list.append(preds[i].cpu().numpy())

            if len(images_list) >= n_samples:
                break

    # ------------------------------------------------------------------ #
    # VẼ LƯỚI ẢNH
    # ------------------------------------------------------------------ #
    n_cols = 4  # [Ảnh gốc | Nhãn thật | Dự đoán | Overlay]
    n_rows = len(images_list)

    fig = plt.figure(figsize=(n_cols * 4, n_rows * 4))
    fig.suptitle("Kết quả phân đoạn U-Net", fontsize=14, fontweight='bold')

    col_titles = ["Ảnh gốc", "Nhãn thật", "Dự đoán", "Overlay"]

    for row_idx, (img, mask_true, mask_pred) in enumerate(
            zip(images_list, masks_list, preds_list)):

        # Chuyển về dạng 2D để hiển thị
        img_2d       = img.squeeze()
        mask_true_2d = mask_true.squeeze()
        mask_pred_2d = mask_pred.squeeze()

        # Overlay: ảnh gốc + viền dự đoán
        overlay = _create_overlay(img_2d, mask_pred_2d)

        for col_idx, (data, cmap, vrange) in enumerate([
            (img_2d,       'gray',  (None, None)),
            (mask_true_2d, 'gray',  (0, 1)),
            (mask_pred_2d, 'gray',  (0, 1)),
            (overlay,      None,    (None, None)),
        ]):
            ax = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + col_idx + 1)

            if cmap and vrange[0] is not None:
                ax.imshow(data, cmap=cmap, vmin=vrange[0], vmax=vrange[1])
            elif cmap:
                ax.imshow(data, cmap=cmap)
            else:
                ax.imshow(data)

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11)
            ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Visualize] Đã lưu predictions: {save_path}")

    plt.show()


def _create_overlay(image: np.ndarray,
                    mask: np.ndarray,
                    alpha: float = 0.4) -> np.ndarray:
    """
    Tạo ảnh overlay: ảnh gốc (grayscale) + mask dự đoán màu đỏ trong suốt.

    Args:
        image (np.ndarray): Ảnh grayscale, shape [H, W], range [0, 1]
        mask  (np.ndarray): Mask nhị phân, shape [H, W], values {0, 1}
        alpha (float):      Độ trong suốt của mask

    Returns:
        np.ndarray: Ảnh RGB overlay, shape [H, W, 3]
    """
    # Chuyển grayscale sang RGB
    img_rgb = np.stack([image, image, image], axis=-1)

    # Tạo màu đỏ cho vùng dự đoán
    mask_color = np.zeros_like(img_rgb)
    mask_color[:, :, 0] = mask  # Kênh đỏ = mask

    # Blend ảnh gốc và màu mask
    overlay = img_rgb * (1 - alpha * mask[:, :, np.newaxis]) + \
              mask_color * alpha

    # Clip về [0, 1]
    overlay = np.clip(overlay, 0, 1)

    return overlay


# =============================================================================
# LƯU KẾT QUẢ PHÂN ĐOẠN
# =============================================================================

def save_predictions(model: nn.Module,
                     dataloader,
                     device: torch.device,
                     output_dir: str,
                     threshold: float = 0.5):
    """
    Dự đoán và lưu tất cả mask ra folder.

    Args:
        model      (nn.Module): Model U-Net đã huấn luyện
        dataloader:             DataLoader tập test
        device:                 GPU/CPU
        output_dir (str):       Thư mục lưu mask dự đoán
        threshold  (float):     Ngưỡng binarize
    """
    import cv2

    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    img_idx = 0
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device, dtype=torch.float32)
            logits = model(images)
            preds  = (torch.sigmoid(logits) > threshold).float()

            # Lưu từng ảnh trong batch
            for i in range(preds.shape[0]):
                pred_np = preds[i].squeeze().cpu().numpy()
                pred_img = (pred_np * 255).astype(np.uint8)

                save_path = os.path.join(output_dir, f"pred_{img_idx:04d}.png")
                cv2.imwrite(save_path, pred_img)

                img_idx += 1

    print(f"[Visualize] Đã lưu {img_idx} ảnh dự đoán vào '{output_dir}'")
