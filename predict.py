"""
=============================================================================
predict.py — Script dự đoán với model đã huấn luyện
=============================================================================

Dùng để:
  - Chạy dự đoán trên ảnh mới (không cần nhãn)
  - Hiển thị kết quả phân đoạn
  - Lưu mask dự đoán ra file

Cách dùng:
    # Dự đoán một ảnh đơn lẻ
    python predict.py --image path/to/image.png

    # Dự đoán toàn bộ thư mục
    python predict.py --folder path/to/folder/

    # Chỉ định checkpoint
    python predict.py --image img.png --checkpoint checkpoints/best_model.pth
=============================================================================
"""

import os
import argparse
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

from config import Config
from model  import UNet


# =============================================================================
# HÀM LOAD MODEL
# =============================================================================

def load_model(checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    """
    Load model U-Net từ checkpoint đã lưu.

    Args:
        checkpoint_path (str):         Đường dẫn tới file .pth
        device          (torch.device): CPU hay GPU
    Returns:
        nn.Module: Model đã load, ở chế độ eval()
    """
    # Khởi tạo model với cùng kiến trúc
    model = UNet(
        in_channels   = Config.IN_CHANNELS,
        num_classes   = Config.NUM_CLASSES,
        bilinear      = Config.BILINEAR_UP,
        base_features = Config.BASE_FEATURES,
    )

    # Load trọng số từ checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model = model.to(device)
    model.eval()  # Chuyển sang chế độ inference

    epoch    = checkpoint.get('epoch', 'N/A')
    val_loss = checkpoint.get('val_loss', 'N/A')
    print(f"[Predict] Đã load model từ epoch {epoch}, val_loss={val_loss:.6f}")

    return model


# =============================================================================
# TIỀN XỬ LÝ ẢNH ĐẦU VÀO
# =============================================================================

def preprocess_image(image_path: str, img_size: int = 512) -> torch.Tensor:
    """
    Đọc và tiền xử lý một ảnh để đưa vào model.

    Quy trình:
        1. Đọc ảnh (grayscale hoặc RGB tuỳ cấu hình)
        2. Resize về img_size × img_size
        3. Normalize về [0, 1]
        4. Thêm batch dimension và channel dimension
        5. Chuyển sang tensor

    Args:
        image_path (str): Đường dẫn tới ảnh
        img_size   (int): Kích thước resize
    Returns:
        Tensor: shape [1, 1, H, W] hoặc [1, 3, H, W], float32
    """
    # Đọc ảnh
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

    # Resize
    image = cv2.resize(image, (img_size, img_size),
                       interpolation=cv2.INTER_LINEAR)

    # Normalize về [0, 1]
    image = image.astype(np.float32) / 255.0

    # Thêm chiều batch và channel: [H, W] → [1, 1, H, W]
    image = np.expand_dims(image, axis=0)  # [1, H, W]
    image = np.expand_dims(image, axis=0)  # [1, 1, H, W]

    # Chuyển sang tensor
    tensor = torch.from_numpy(image)

    return tensor


# =============================================================================
# DỰ ĐOÁN MỘT ẢNH
# =============================================================================

def predict_single(model: torch.nn.Module,
                   image_path: str,
                   device: torch.device,
                   threshold: float = 0.5,
                   save_dir: str = None,
                   show: bool = True):
    """
    Dự đoán mask phân đoạn cho một ảnh đơn lẻ.

    Args:
        model      (nn.Module): Model đã load
        image_path (str):       Đường dẫn ảnh đầu vào
        device:                 CPU hay GPU
        threshold  (float):     Ngưỡng binarize (0.5)
        save_dir   (str):       Thư mục lưu kết quả
        show       (bool):      Có hiển thị kết quả không
    Returns:
        np.ndarray: Mask dự đoán nhị phân, shape [H, W]
    """
    # Tiền xử lý
    input_tensor = preprocess_image(image_path, Config.IMG_SIZE)
    input_tensor = input_tensor.to(device)

    # Dự đoán (không tính gradient)
    with torch.no_grad():
        logits = model(input_tensor)                           # [1, 1, H, W]
        probs  = torch.sigmoid(logits)                         # [1, 1, H, W]
        mask   = (probs > threshold).float()                   # Binary mask

    # Chuyển về numpy
    mask_np = mask.squeeze().cpu().numpy()            # [H, W]
    prob_np = probs.squeeze().cpu().numpy()           # [H, W]

    # Đọc ảnh gốc để hiển thị
    img_original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img_original = cv2.resize(img_original, (Config.IMG_SIZE, Config.IMG_SIZE))
    img_normalized = img_original.astype(np.float32) / 255.0

    # Hiển thị kết quả
    if show:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f"Kết quả phân đoạn: {os.path.basename(image_path)}",
                     fontsize=13, fontweight='bold')

        axes[0].imshow(img_normalized, cmap='gray')
        axes[0].set_title("Ảnh gốc")
        axes[0].axis('off')

        axes[1].imshow(prob_np, cmap='hot', vmin=0, vmax=1)
        axes[1].set_title("Xác suất dự đoán (Heatmap)")
        axes[1].axis('off')
        plt.colorbar(plt.cm.ScalarMappable(cmap='hot'), ax=axes[1], fraction=0.046)

        axes[2].imshow(mask_np, cmap='gray', vmin=0, vmax=1)
        axes[2].set_title(f"Mask nhị phân (ngưỡng={threshold})")
        axes[2].axis('off')

        plt.tight_layout()
        plt.show()

    # Lưu kết quả nếu có save_dir
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        filename   = os.path.splitext(os.path.basename(image_path))[0]
        mask_uint8 = (mask_np * 255).astype(np.uint8)

        # Lưu mask nhị phân
        mask_path = os.path.join(save_dir, f"{filename}_mask.png")
        cv2.imwrite(mask_path, mask_uint8)

        # Lưu heatmap xác suất
        prob_uint8 = (prob_np * 255).astype(np.uint8)
        prob_path  = os.path.join(save_dir, f"{filename}_prob.png")
        cv2.imwrite(prob_path, prob_uint8)

        print(f"[Predict] Đã lưu: {mask_path}")

    return mask_np


# =============================================================================
# DỰ ĐOÁN TOÀN BỘ THƯMC MỤC
# =============================================================================

def predict_folder(model: torch.nn.Module,
                   folder_path: str,
                   device: torch.device,
                   threshold: float = 0.5,
                   save_dir: str = None):
    """
    Dự đoán cho tất cả ảnh trong một thư mục.

    Args:
        model        (nn.Module): Model đã load
        folder_path  (str):       Đường dẫn thư mục ảnh
        device:                   CPU hay GPU
        threshold    (float):     Ngưỡng binarize
        save_dir     (str):       Thư mục lưu kết quả
    """
    # Lấy danh sách ảnh
    supported_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    image_files = [
        f for f in sorted(os.listdir(folder_path))
        if os.path.splitext(f)[1].lower() in supported_exts
    ]

    print(f"[Predict] Tìm thấy {len(image_files)} ảnh trong '{folder_path}'")

    for idx, filename in enumerate(image_files, 1):
        img_path = os.path.join(folder_path, filename)
        print(f"  [{idx:3d}/{len(image_files)}] Đang xử lý: {filename}")

        predict_single(
            model      = model,
            image_path = img_path,
            device     = device,
            threshold  = threshold,
            save_dir   = save_dir,
            show       = False,  # Không hiển thị từng ảnh khi chạy batch
        )

    print(f"\n[Predict] Hoàn tất! Kết quả lưu tại: {save_dir}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Parse argument và chạy dự đoán."""

    parser = argparse.ArgumentParser(
        description='Dự đoán phân đoạn ảnh với U-Net đã huấn luyện'
    )

    parser.add_argument('--image',      type=str, default=None,
                        help='Đường dẫn tới một ảnh đơn lẻ')
    parser.add_argument('--folder',     type=str, default=None,
                        help='Đường dẫn thư mục chứa nhiều ảnh')
    parser.add_argument('--checkpoint', type=str,
                        default=os.path.join(Config.CHECKPOINT_DIR, 'best_model.pth'),
                        help='Đường dẫn tới checkpoint .pth')
    parser.add_argument('--output',     type=str,
                        default=os.path.join(Config.OUTPUT_DIR, 'predictions'),
                        help='Thư mục lưu kết quả')
    parser.add_argument('--threshold',  type=float, default=Config.THRESHOLD,
                        help='Ngưỡng binarize (mặc định: 0.5)')
    parser.add_argument('--no-show',    action='store_true',
                        help='Không hiển thị ảnh kết quả')

    args = parser.parse_args()

    # Kiểm tra đầu vào
    if args.image is None and args.folder is None:
        # Nếu không truyền argument, chạy demo với tập test
        print("[Predict] Không có đầu vào → Chạy demo với tập test")
        args.folder = Config.TEST_IMG_DIR
        args.output = os.path.join(Config.OUTPUT_DIR, 'demo_predictions')

    # Lấy device
    device = Config.get_device()
    print(f"[Predict] Device: {device}")

    # Kiểm tra checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"❌ Không tìm thấy checkpoint: {args.checkpoint}")
        print("   Hãy chạy train.py trước để huấn luyện model!")
        return

    # Load model
    model = load_model(args.checkpoint, device)

    # Dự đoán
    if args.image:
        predict_single(
            model      = model,
            image_path = args.image,
            device     = device,
            threshold  = args.threshold,
            save_dir   = args.output,
            show       = not args.no_show,
        )

    elif args.folder:
        predict_folder(
            model       = model,
            folder_path = args.folder,
            device      = device,
            threshold   = args.threshold,
            save_dir    = args.output,
        )


if __name__ == '__main__':
    main()
