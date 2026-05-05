"""
=============================================================================
config.py — Cấu hình tập trung cho toàn bộ dự án U-Net
=============================================================================

File này chứa TẤT CẢ các tham số cần thiết để chạy thí nghiệm.
Thay vì hard-code ở nhiều nơi, tất cả cấu hình được tập trung ở đây.

Cách sử dụng:
    from config import Config
    cfg = Config()
    print(cfg.LEARNING_RATE)

Cấu trúc:
    - Đường dẫn dữ liệu
    - Tham số model
    - Tham số huấn luyện
    - Cấu hình augmentation
    - Tham số đánh giá
=============================================================================
"""

import os
import torch


class Config:
    """
    Lớp cấu hình tập trung — tất cả tham số ở một nơi.

    Theo bài báo (mục 2 — Training):
        - Batch size: 1 (bài báo dùng 1 ảnh/batch)
        - Optimizer: SGD với momentum=0.99
        - Weight decay: 5e-4 (L2 regularization)
        - Learning rate: tuỳ chỉnh theo thực nghiệm
    """

    # ------------------------------------------------------------------ #
    # ĐƯỜNG DẪN DỮ LIỆU
    # ------------------------------------------------------------------ #
    # Tự động lấy đường dẫn tuyệt đối của thư mục chứa file config.py
    ROOT_DIR    = os.path.dirname(os.path.abspath(__file__))
    
    # Dữ liệu hiện tại nằm trong folder 'Du lieu' cùng cấp với config.py
    DATA_DIR    = os.path.join(ROOT_DIR, "Du lieu")

    TRAIN_IMG_DIR   = os.path.join(DATA_DIR, "train", "imgs")
    TRAIN_MASK_DIR  = os.path.join(DATA_DIR, "train", "labels")
    TEST_IMG_DIR    = os.path.join(DATA_DIR, "test",  "imgs")
    TEST_MASK_DIR   = os.path.join(DATA_DIR, "test",  "labels")

    # Thư mục lưu kết quả
    OUTPUT_DIR      = os.path.join(ROOT_DIR, "outputs")
    CHECKPOINT_DIR  = os.path.join(ROOT_DIR, "checkpoints")
    LOG_DIR         = os.path.join(ROOT_DIR, "logs")

    # ------------------------------------------------------------------ #
    # THAM SỐ MODEL
    # ------------------------------------------------------------------ #
    IN_CHANNELS     = 1           # 1: grayscale, 3: RGB
    NUM_CLASSES     = 1           # 1: binary segmentation
    BASE_FEATURES   = 64          # Số filter tầng đầu (64 theo bài báo)
    BILINEAR_UP     = False       # False: dùng ConvTranspose2d (bài báo gốc)
                                  # True: dùng bilinear upsample

    # ------------------------------------------------------------------ #
    # THAM SỐ XỬ LÝ ẢNH
    # ------------------------------------------------------------------ #
    IMG_SIZE        = 512         # Resize ảnh về kích thước này (vuông)

    # ------------------------------------------------------------------ #
    # THAM SỐ HUẤN LUYỆN
    # ------------------------------------------------------------------ #
    BATCH_SIZE      = 2           # Bài báo gốc dùng batch_size=1
                                  # Tăng lên 2 nếu đủ VRAM
    EPOCHS          = 100         # Số epoch tối đa
    LEARNING_RATE   = 1e-3        # Learning rate ban đầu

    # Optimizer (chọn 'adam' hoặc 'sgd')
    # Bài báo gốc: SGD với momentum=0.99
    # Adam thường hội tụ nhanh hơn và ổn định hơn
    OPTIMIZER       = 'adam'      # 'adam' | 'sgd'
    MOMENTUM        = 0.99        # Chỉ dùng khi OPTIMIZER='sgd' (theo bài báo)
    WEIGHT_DECAY    = 5e-4        # L2 regularization (theo bài báo)

    # ------------------------------------------------------------------ #
    # HÀM LOSS
    # ------------------------------------------------------------------ #
    # Chọn hàm loss: 'bce', 'dice', 'bce_dice'
    # Bài báo gốc dùng cross-entropy (= 'bce' ở đây)
    # 'bce_dice' thường cho kết quả tốt nhất trong thực tế
    LOSS_FUNCTION   = 'bce_dice'
    BCE_WEIGHT      = 0.5         # Trọng số BCE trong BCE+Dice loss

    # ------------------------------------------------------------------ #
    # LEARNING RATE SCHEDULER
    # ------------------------------------------------------------------ #
    USE_SCHEDULER   = True        # Có dùng LR scheduler không
    SCHEDULER_TYPE  = 'reduce_on_plateau'   # 'step' | 'cosine' | 'reduce_on_plateau'
    LR_FACTOR       = 0.5         # Giảm LR theo hệ số này
    LR_PATIENCE     = 7           # Chờ N epoch không cải thiện thì giảm LR
    LR_MIN          = 1e-6        # LR tối thiểu

    # ------------------------------------------------------------------ #
    # EARLY STOPPING
    # ------------------------------------------------------------------ #
    EARLY_STOPPING_PATIENCE = 15  # Dừng sau N epoch không cải thiện

    # ------------------------------------------------------------------ #
    # DATA AUGMENTATION
    # ------------------------------------------------------------------ #
    AUGMENT_TRAIN   = True        # Có augment tập train không
    VAL_SPLIT       = 0.15        # Tỉ lệ tách val từ train (15%)

    # Tham số Elastic Deformation (theo bài báo)
    ELASTIC_ALPHA   = 34.0        # Cường độ biến dạng
    ELASTIC_SIGMA   = 4.0         # Độ mịn biến dạng

    # ------------------------------------------------------------------ #
    # WEIGHT MAP (THEO BÀI BÁO)
    # ------------------------------------------------------------------ #
    USE_WEIGHT_MAP  = False       # Có dùng weight map không
    WMAP_W0         = 10.0        # Hệ số khuếch đại (theo bài báo: 10)
    WMAP_SIGMA      = 5.0         # Độ rộng Gaussian (theo bài báo: 5)

    # ------------------------------------------------------------------ #
    # ĐÁNH GIÁ VÀ VISUALIZE
    # ------------------------------------------------------------------ #
    THRESHOLD       = 0.5         # Ngưỡng binarize dự đoán
    N_DISPLAY       = 5           # Số ảnh hiển thị khi visualize

    # ------------------------------------------------------------------ #
    # HARDWARE
    # ------------------------------------------------------------------ #
    DEVICE          = 'auto'      # 'auto': tự chọn GPU nếu có, 'cpu', 'cuda'
    NUM_WORKERS     = 0           # Số worker DataLoader (0 cho Windows)
    SEED            = 42          # Random seed cho tái lập kết quả

    # ------------------------------------------------------------------ #
    # PHƯƠNG THỨC TIỆN ÍCH
    # ------------------------------------------------------------------ #

    @classmethod
    def get_device(cls) -> torch.device:
        """Trả về torch.device dựa trên cấu hình."""
        if cls.DEVICE == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(cls.DEVICE)

    @classmethod
    def create_dirs(cls):
        """Tạo tất cả thư mục output nếu chưa tồn tại."""
        for d in [cls.OUTPUT_DIR, cls.CHECKPOINT_DIR, cls.LOG_DIR]:
            os.makedirs(d, exist_ok=True)
        print("[Config] Đã tạo thư mục output.")

    @classmethod
    def print_config(cls):
        """In ra tất cả cấu hình hiện tại."""
        print("\n" + "="*60)
        print("  CẤU HÌNH THỰC NGHIỆM U-NET")
        print("="*60)
        for key, value in vars(cls).items():
            if not key.startswith('_') and not callable(value):
                print(f"  {key:<25} = {value}")
        print("="*60 + "\n")


# =============================================================================
# KIỂM TRA NHANH
# =============================================================================
if __name__ == '__main__':
    Config.print_config()
    Config.create_dirs()

    device = Config.get_device()
    print(f"\nDevice được sử dụng: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
