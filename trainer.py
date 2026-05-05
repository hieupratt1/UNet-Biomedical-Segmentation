"""
=============================================================================
trainer.py — Vòng lặp huấn luyện và đánh giá U-Net
=============================================================================

Module này chứa:
  1. Trainer: Class quản lý toàn bộ quá trình huấn luyện
     - train_one_epoch(): Huấn luyện 1 epoch
     - validate():        Đánh giá trên tập validation
     - fit():             Vòng lặp huấn luyện đầy đủ qua nhiều epoch
  2. EarlyStopping: Dừng sớm khi model không cải thiện
  3. Checkpoint: Lưu và load model tốt nhất

Tham khảo bài báo (mục 2 — Training):
    "We use stochastic gradient descent... The energy function is computed
    by a pixel-wise soft-max over the final feature map combined with the
    cross entropy loss function."

    "We favor large input tiles over a large batch size and hence reduce
    the batch to a single image... We use a high momentum (0.99) so that
    a large number of the previously seen training samples determine the
    update in the current optimization step."

    Tham số optimizer theo bài báo:
        - Optimizer: SGD với momentum=0.99 (bài báo)
          (Hiện đại thường dùng Adam thay vì SGD)
        - Learning rate: theo thực nghiệm
=============================================================================
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, List

from metrics import evaluate_model


# =============================================================================
# EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """
    Dừng huấn luyện sớm khi validation loss không cải thiện sau N epoch.

    Mục đích:
        Tránh overfitting — khi model bắt đầu học thuộc lòng tập train
        thay vì học đặc trưng tổng quát.

    Cơ chế:
        - Theo dõi validation loss tốt nhất
        - Nếu sau `patience` epoch liên tiếp không cải thiện → dừng
        - Lưu trạng thái model tốt nhất

    Args:
        patience  (int):   Số epoch chờ trước khi dừng (default=10)
        min_delta (float): Cải thiện tối thiểu được coi là "có cải thiện"
        verbose   (bool):  In thông báo hay không
    """

    def __init__(self,
                 patience: int = 10,
                 min_delta: float = 1e-4,
                 verbose: bool = True):
        self.patience   = patience
        self.min_delta  = min_delta
        self.verbose    = verbose

        self.best_loss  = np.inf   # Loss tốt nhất từ trước đến nay
        self.counter    = 0        # Đếm số epoch không cải thiện
        self.stop       = False    # Tín hiệu dừng huấn luyện

    def __call__(self, val_loss: float) -> bool:
        """
        Gọi sau mỗi epoch để kiểm tra xem có nên dừng không.

        Args:
            val_loss (float): Validation loss của epoch hiện tại
        Returns:
            bool: True nếu nên dừng, False nếu tiếp tục
        """
        if val_loss < self.best_loss - self.min_delta:
            # Model đã cải thiện
            self.best_loss = val_loss
            self.counter   = 0
            if self.verbose:
                print(f"  [EarlyStopping] Validation loss cải thiện → {val_loss:.6f}")
        else:
            # Model không cải thiện
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] Không cải thiện. Counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.stop = True
                if self.verbose:
                    print(f"  [EarlyStopping] Dừng sớm sau {self.patience} epoch không cải thiện!")

        return self.stop


# =============================================================================
# CLASS TRAINER CHÍNH
# =============================================================================

class Trainer:
    """
    Quản lý toàn bộ quá trình huấn luyện U-Net.

    Chức năng:
        - Vòng lặp train/validate qua nhiều epoch
        - Lưu checkpoint model tốt nhất
        - Early stopping
        - Ghi lại lịch sử loss/metric
        - Tự động chọn CPU/GPU

    Args:
        model          (nn.Module):  Model U-Net
        optimizer:                   Optimizer (Adam/SGD)
        criterion      (nn.Module):  Hàm loss
        device         (str):        'cuda' hoặc 'cpu'
        checkpoint_dir (str):        Thư mục lưu checkpoint
        scheduler:                   Learning rate scheduler (tuỳ chọn)
    """

    def __init__(self,
                 model: nn.Module,
                 optimizer,
                 criterion: nn.Module,
                 device: str = 'auto',
                 checkpoint_dir: str = './checkpoints',
                 scheduler=None):

        # Tự động chọn GPU nếu có
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"[Trainer] Sử dụng device: {self.device}")
        if self.device.type == 'cuda':
            print(f"  GPU: {torch.cuda.get_device_name(0)}")

        # Đưa model lên device
        self.model     = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler

        # Tạo thư mục lưu checkpoint
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Lịch sử huấn luyện (để vẽ biểu đồ sau)
        self.history: Dict[str, List[float]] = {
            'train_loss': [],
            'val_loss':   [],
            'val_dice':   [],
            'val_iou':    [],
        }

        self.best_val_loss = np.inf

    # ------------------------------------------------------------------ #
    # TRAIN 1 EPOCH
    # ------------------------------------------------------------------ #

    def train_one_epoch(self, train_loader) -> float:
        """
        Huấn luyện model qua 1 epoch đầy đủ.

        Quy trình mỗi batch:
            1. Đưa dữ liệu lên GPU
            2. Forward pass: tính logit từ model
            3. Tính loss giữa logit và target
            4. Backward pass: tính gradient
            5. Cập nhật trọng số (optimizer.step)

        Returns:
            float: Train loss trung bình của epoch
        """
        self.model.train()   # Bật chế độ train (BatchNorm + Dropout hoạt động)
        total_loss = 0.0
        n_batches  = 0

        for batch_idx, (images, masks) in enumerate(train_loader):
            # --- Đưa dữ liệu lên device ---
            images = images.to(self.device, dtype=torch.float32)
            masks  = masks.to(self.device,  dtype=torch.float32)

            # --- Xoá gradient từ bước trước ---
            self.optimizer.zero_grad()

            # --- Forward pass ---
            logits = self.model(images)   # shape: [B, num_classes, H, W]

            # --- Tính loss ---
            loss = self.criterion(logits, masks)

            # --- Backward pass: tính gradient ---
            loss.backward()

            # --- Gradient Clipping (tránh gradient explosion) ---
            # Clip gradient norm về tối đa 1.0 để ổn định huấn luyện
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # --- Cập nhật trọng số ---
            self.optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        # Trả về loss trung bình của epoch
        avg_loss = total_loss / n_batches
        return avg_loss

    # ------------------------------------------------------------------ #
    # VALIDATE
    # ------------------------------------------------------------------ #

    def validate(self, val_loader) -> Dict[str, float]:
        """
        Đánh giá model trên tập validation.

        Trong quá trình validate:
            - Tắt gradient computation (torch.no_grad()) để tiết kiệm bộ nhớ
            - Model ở chế độ eval() (BatchNorm dùng running statistics)

        Returns:
            Dict chứa: val_loss, dice, iou, pixel_acc, precision, recall
        """
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(self.device, dtype=torch.float32)
                masks  = masks.to(self.device,  dtype=torch.float32)

                # Forward pass
                logits = self.model(images)

                # Tính loss
                loss = self.criterion(logits, masks)
                total_loss += loss.item()
                n_batches  += 1

        # Loss trung bình
        avg_val_loss = total_loss / n_batches

        # Tính các metric chi tiết (dice, iou, ...)
        metrics = evaluate_model(self.model, val_loader, self.device)
        metrics['val_loss'] = avg_val_loss

        return metrics

    # ------------------------------------------------------------------ #
    # VÒNG LẶP HUẤN LUYỆN CHÍNH
    # ------------------------------------------------------------------ #

    def fit(self,
            train_loader,
            val_loader,
            epochs: int = 50,
            early_stopping_patience: int = 15) -> Dict[str, List[float]]:
        """
        Vòng lặp huấn luyện đầy đủ qua `epochs` epoch.

        Quy trình mỗi epoch:
            1. train_one_epoch() → train loss
            2. validate()        → val loss + metrics
            3. Lưu checkpoint nếu val_loss cải thiện
            4. Cập nhật learning rate scheduler
            5. Kiểm tra early stopping

        Args:
            train_loader:              DataLoader tập train
            val_loader:                DataLoader tập validation
            epochs              (int): Số epoch tối đa
            early_stopping_patience:   Ngưỡng EarlyStopping
        Returns:
            history (Dict): Lịch sử train/val loss và metric
        """
        # Khởi tạo Early Stopping
        early_stopper = EarlyStopping(patience=early_stopping_patience, verbose=True)

        print(f"\n{'='*60}")
        print(f"  BẮT ĐẦU HUẤN LUYỆN — Tối đa {epochs} epochs")
        print(f"{'='*60}\n")

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            # ---- Huấn luyện 1 epoch ----
            train_loss = self.train_one_epoch(train_loader)

            # ---- Đánh giá trên tập validation ----
            val_metrics = self.validate(val_loader)
            val_loss = val_metrics['val_loss']

            # ---- Lưu vào lịch sử ----
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_dice'].append(val_metrics['dice'])
            self.history['val_iou'].append(val_metrics['iou'])

            # ---- Cập nhật learning rate ----
            if self.scheduler is not None:
                # ReduceLROnPlateau cần truyền val_loss
                if hasattr(self.scheduler, 'is_better'):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # ---- In kết quả epoch ----
            elapsed = time.time() - epoch_start
            print(f"Epoch [{epoch:3d}/{epochs}] | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Dice: {val_metrics['dice']:.4f} | "
                  f"IoU: {val_metrics['iou']:.4f} | "
                  f"Time: {elapsed:.1f}s")

            # ---- Lưu checkpoint nếu model tốt nhất ----
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, val_metrics)
                print(f"  ✓ Đã lưu model tốt nhất (val_loss={val_loss:.6f})")

            # ---- Kiểm tra Early Stopping ----
            if early_stopper(val_loss):
                print(f"\n⚠  Early Stopping tại epoch {epoch}!")
                break

        print(f"\n{'='*60}")
        print(f"  HOÀN THÀNH HUẤN LUYỆN")
        print(f"  Best Val Loss: {self.best_val_loss:.6f}")
        print(f"{'='*60}\n")

        return self.history

    # ------------------------------------------------------------------ #
    # LƯU VÀ LOAD CHECKPOINT
    # ------------------------------------------------------------------ #

    def save_checkpoint(self, epoch: int, val_loss: float, metrics: dict):
        """
        Lưu checkpoint model tốt nhất.

        Checkpoint gồm:
            - Trạng thái model (state_dict)
            - Trạng thái optimizer (để tiếp tục huấn luyện)
            - Epoch hiện tại
            - Val loss
            - Các metric

        Args:
            epoch    (int):   Epoch hiện tại
            val_loss (float): Validation loss
            metrics  (dict):  Các metric đánh giá
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, 'best_model.pth')

        torch.save({
            'epoch':                epoch,
            'model_state_dict':     self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss':             val_loss,
            'metrics':              metrics,
        }, checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str) -> dict:
        """
        Load checkpoint đã lưu.

        Args:
            checkpoint_path (str): Đường dẫn tới file checkpoint
        Returns:
            dict: Thông tin checkpoint (epoch, val_loss, metrics)
        """
        print(f"[Trainer] Load checkpoint từ: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Restore trạng thái model và optimizer
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        epoch    = checkpoint['epoch']
        val_loss = checkpoint['val_loss']
        print(f"  → Đã load model từ epoch {epoch}, val_loss={val_loss:.6f}")

        return checkpoint
