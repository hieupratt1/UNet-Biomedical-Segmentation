"""
=============================================================================
train.py — Script chính để huấn luyện U-Net
=============================================================================

Đây là điểm vào (entry point) chính của toàn bộ dự án.
Chạy file này để bắt đầu huấn luyện:

    python train.py

Quy trình:
    1. Load cấu hình từ config.py
    2. Khởi tạo DataLoader (train, val, test)
    3. Khởi tạo model U-Net
    4. Khởi tạo optimizer, scheduler, loss function
    5. Huấn luyện qua nhiều epoch (với early stopping)
    6. Đánh giá trên tập test với model tốt nhất
    7. Visualize kết quả và lưu biểu đồ

Tham chiếu bài báo:
    Ronneberger et al. (2015) — Tất cả tham số mặc định được chọn
    dựa trên mô tả trong mục 2 (Training) của bài báo.
=============================================================================
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import json
from datetime import datetime

# Import các module tự viết
from config  import Config
from model   import UNet
from dataset import get_dataloaders
from losses  import BCEDiceLoss, DiceLoss, WeightedBCELoss
from trainer import Trainer
from metrics import evaluate_model
from visualize import plot_training_curves, plot_predictions, save_predictions


# =============================================================================
# CỐ ĐỊNH SEED ĐỂ TÁI LẬP KẾT QUẢ
# =============================================================================

def set_seed(seed: int):
    """
    Đặt random seed cho tất cả thư viện để đảm bảo tính tái lập.

    Args:
        seed (int): Giá trị seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Tắt các tối ưu hoá không deterministic của CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False


# =============================================================================
# HÀM KHỞI TẠO OPTIMIZER
# =============================================================================

def build_optimizer(model: nn.Module):
    """
    Khởi tạo optimizer theo cấu hình.

    Bài báo gốc dùng SGD với momentum=0.99.
    Trong thực tế, Adam thường cho kết quả tốt và ổn định hơn.

    Args:
        model: Model U-Net
    Returns:
        Optimizer
    """
    if Config.OPTIMIZER.lower() == 'sgd':
        # SGD với momentum cao (theo bài báo gốc)
        optimizer = optim.SGD(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            momentum=Config.MOMENTUM,
            weight_decay=Config.WEIGHT_DECAY
        )
        print(f"[Optimizer] SGD — lr={Config.LEARNING_RATE}, "
              f"momentum={Config.MOMENTUM}, wd={Config.WEIGHT_DECAY}")

    elif Config.OPTIMIZER.lower() == 'adam':
        # Adam — thực tế phổ biến hơn, không cần điều chỉnh LR nhiều
        optimizer = optim.Adam(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY
        )
        print(f"[Optimizer] Adam — lr={Config.LEARNING_RATE}, "
              f"wd={Config.WEIGHT_DECAY}")

    else:
        raise ValueError(f"Optimizer không hợp lệ: {Config.OPTIMIZER}")

    return optimizer


# =============================================================================
# HÀM KHỞI TẠO SCHEDULER
# =============================================================================

def build_scheduler(optimizer):
    """
    Khởi tạo learning rate scheduler.

    Các loại scheduler:
        - 'reduce_on_plateau': Giảm LR khi val_loss không cải thiện
          (thường hiệu quả nhất cho bài toán này)
        - 'step':    Giảm LR sau mỗi N epoch cố định
        - 'cosine':  Giảm LR theo hàm cosine

    Args:
        optimizer: Optimizer đã khởi tạo
    Returns:
        Scheduler (hoặc None nếu tắt)
    """
    if not Config.USE_SCHEDULER:
        return None

    stype = Config.SCHEDULER_TYPE.lower()

    if stype == 'reduce_on_plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',            # Giảm khi metric giảm
            factor=Config.LR_FACTOR,
            patience=Config.LR_PATIENCE,
            min_lr=Config.LR_MIN,
            verbose=True
        )
        print(f"[Scheduler] ReduceLROnPlateau — "
              f"factor={Config.LR_FACTOR}, patience={Config.LR_PATIENCE}")

    elif stype == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=20, gamma=Config.LR_FACTOR
        )
        print(f"[Scheduler] StepLR — step=20, gamma={Config.LR_FACTOR}")

    elif stype == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=Config.EPOCHS, eta_min=Config.LR_MIN
        )
        print(f"[Scheduler] CosineAnnealing — T_max={Config.EPOCHS}")

    else:
        raise ValueError(f"Scheduler không hợp lệ: {stype}")

    return scheduler


# =============================================================================
# HÀM KHỞI TẠO LOSS FUNCTION
# =============================================================================

def build_criterion():
    """
    Khởi tạo hàm loss theo cấu hình.

    Returns:
        nn.Module: Hàm loss
    """
    ltype = Config.LOSS_FUNCTION.lower()

    if ltype == 'bce':
        # Binary Cross-Entropy — đơn giản, theo bài báo gốc
        criterion = nn.BCEWithLogitsLoss()
        print("[Loss] BCEWithLogitsLoss")

    elif ltype == 'dice':
        # Dice Loss — tốt cho imbalanced data
        criterion = DiceLoss()
        print("[Loss] DiceLoss")

    elif ltype == 'bce_dice':
        # Kết hợp BCE + Dice — thường cho kết quả tốt nhất
        criterion = BCEDiceLoss(bce_weight=Config.BCE_WEIGHT)
        print(f"[Loss] BCEDiceLoss — bce_weight={Config.BCE_WEIGHT}")

    else:
        raise ValueError(f"Loss function không hợp lệ: {ltype}")

    return criterion


# =============================================================================
# VÒNG LẶP CHÍNH
# =============================================================================

def main():
    """Hàm chính — chạy toàn bộ pipeline huấn luyện."""

    # ------------------------------------------------------------------ #
    # BƯỚC 0: KHỞI TẠO
    # ------------------------------------------------------------------ #
    set_seed(Config.SEED)
    Config.create_dirs()
    Config.print_config()

    # Lấy timestamp để đặt tên run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n[Run] Bắt đầu lúc: {timestamp}")

    # ------------------------------------------------------------------ #
    # BƯỚC 1: TẠO DATALOADER
    # ------------------------------------------------------------------ #
    print("\n[1/5] Khởi tạo DataLoader...")
    train_loader, val_loader, test_loader = get_dataloaders(
        train_img_dir  = Config.TRAIN_IMG_DIR,
        train_mask_dir = Config.TRAIN_MASK_DIR,
        test_img_dir   = Config.TEST_IMG_DIR,
        test_mask_dir  = Config.TEST_MASK_DIR,
        img_size       = Config.IMG_SIZE,
        batch_size     = Config.BATCH_SIZE,
        val_split      = Config.VAL_SPLIT,
        num_workers    = Config.NUM_WORKERS,
        seed           = Config.SEED,
    )

    # ------------------------------------------------------------------ #
    # BƯỚC 2: KHỞI TẠO MODEL
    # ------------------------------------------------------------------ #
    print("\n[2/5] Khởi tạo Model U-Net...")
    model = UNet(
        in_channels   = Config.IN_CHANNELS,
        num_classes   = Config.NUM_CLASSES,
        bilinear      = Config.BILINEAR_UP,
        base_features = Config.BASE_FEATURES,
    )

    # In thông tin model
    total_params = model.count_parameters()
    print(f"  Tổng số tham số: {total_params:,}")
    print(f"  (Bài báo gốc có ~31M tham số)")

    # ------------------------------------------------------------------ #
    # BƯỚC 3: KHỞI TẠO OPTIMIZER, SCHEDULER, LOSS
    # ------------------------------------------------------------------ #
    print("\n[3/5] Khởi tạo Optimizer, Scheduler, Loss...")
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)
    criterion = build_criterion()

    # ------------------------------------------------------------------ #
    # BƯỚC 4: HUẤN LUYỆN
    # ------------------------------------------------------------------ #
    print("\n[4/5] Bắt đầu Huấn luyện...")
    trainer = Trainer(
        model          = model,
        optimizer      = optimizer,
        criterion      = criterion,
        device         = Config.DEVICE,
        checkpoint_dir = Config.CHECKPOINT_DIR,
        scheduler      = scheduler,
    )

    # Chạy vòng lặp huấn luyện
    history = trainer.fit(
        train_loader            = train_loader,
        val_loader              = val_loader,
        epochs                  = Config.EPOCHS,
        early_stopping_patience = Config.EARLY_STOPPING_PATIENCE,
    )

    # ------------------------------------------------------------------ #
    # BƯỚC 5: ĐÁNH GIÁ TRÊN TẬP TEST VỚI MODEL TỐT NHẤT
    # ------------------------------------------------------------------ #
    print("\n[5/5] Đánh giá trên tập Test...")

    # Load model tốt nhất từ checkpoint
    best_ckpt = os.path.join(Config.CHECKPOINT_DIR, 'best_model.pth')
    if os.path.exists(best_ckpt):
        trainer.load_checkpoint(best_ckpt)

    # Đánh giá trên tập test
    test_metrics = evaluate_model(
        model      = trainer.model,
        dataloader = test_loader,
        device     = trainer.device,
        threshold  = Config.THRESHOLD,
    )

    print("\n" + "="*50)
    print("  KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")
    print("="*50)
    for metric_name, value in test_metrics.items():
        print(f"  {metric_name:<15}: {value:.4f}")
    print("="*50)

    # ------------------------------------------------------------------ #
    # LƯU KẾT QUẢ
    # ------------------------------------------------------------------ #

    # Lưu metrics ra file JSON
    results = {
        'timestamp':    timestamp,
        'config': {k: str(v) for k, v in vars(Config).items()
                   if not k.startswith('_') and not callable(v)},
        'test_metrics': test_metrics,
        'history':      history,
    }
    results_path = os.path.join(Config.LOG_DIR, f'results_{timestamp}.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Log] Đã lưu kết quả: {results_path}")

    # Vẽ và lưu biểu đồ huấn luyện
    curves_path = os.path.join(Config.OUTPUT_DIR, f'training_curves_{timestamp}.png')
    plot_training_curves(history, save_path=curves_path)

    # Visualize N ảnh kết quả
    preds_vis_path = os.path.join(Config.OUTPUT_DIR, f'predictions_{timestamp}.png')
    plot_predictions(
        model      = trainer.model,
        dataloader = test_loader,
        device     = trainer.device,
        n_samples  = Config.N_DISPLAY,
        threshold  = Config.THRESHOLD,
        save_path  = preds_vis_path,
    )

    # Lưu tất cả mask dự đoán
    pred_masks_dir = os.path.join(Config.OUTPUT_DIR, 'pred_masks')
    save_predictions(
        model      = trainer.model,
        dataloader = test_loader,
        device     = trainer.device,
        output_dir = pred_masks_dir,
        threshold  = Config.THRESHOLD,
    )

    print("\n✅ Hoàn tất! Tất cả kết quả đã được lưu vào:", Config.OUTPUT_DIR)


# =============================================================================
# ĐIỂM VÀO
# =============================================================================
if __name__ == '__main__':
    main()
