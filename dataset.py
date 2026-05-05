"""
=============================================================================
dataset.py — Dataset và Data Augmentation cho U-Net
=============================================================================

Module này đảm nhiệm:
  1. SegmentationDataset: Load ảnh + mask, normalize, augment, trả về tensor
  2. get_dataloaders: Tạo DataLoader cho tập train và test
  3. Data Augmentation: Flip, Rotate, Elastic Deformation (theo bài báo)

Tài liệu tham khảo:
    Ronneberger et al. (2015), mục 2 "Data Augmentation":
        "We use excessive data augmentation by applying elastic deformations
        to the available training images. This seems to be the key concept to
        train a segmentation network with very few images... we use random
        elastic deformations on the training images."
=============================================================================
"""

import os
import cv2
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
import random


# =============================================================================
# LỚP DATASET
# =============================================================================

class SegmentationDataset(Dataset):
    """
    Dataset cho bài toán phân đoạn ảnh y tế.

    Cấu trúc thư mục mong đợi:
        data_dir/
        ├── imgs/       ← Ảnh gốc   (*.png, *.jpg, ...)
        └── labels/     ← Mask nhãn (*.png, *.jpg, ...)

    Mỗi ảnh và mask được đặt tên tương ứng nhau (cùng tên file).

    Quy trình xử lý mỗi mẫu:
        1. Đọc ảnh và mask từ ổ đĩa
        2. Resize về kích thước chuẩn
        3. Binarize mask (0 hoặc 1)
        4. Áp dụng augmentation (nếu ở chế độ train)
        5. Normalize ảnh (mean/std của ImageNet hoặc [0,1])
        6. Chuyển sang tensor PyTorch
    """

    def __init__(self,
                 img_dir: str,
                 mask_dir: str,
                 img_size: int = 512,
                 augment: bool = False):
        """
        Args:
            img_dir   (str):  Đường dẫn tới thư mục chứa ảnh
            mask_dir  (str):  Đường dẫn tới thư mục chứa mask
            img_size  (int):  Kích thước resize ảnh (vuông)
            augment   (bool): Có áp dụng augmentation không (chỉ train)
        """
        self.img_dir  = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment  = augment

        # Lấy danh sách tên file và sắp xếp để đảm bảo ảnh và mask khớp nhau
        self.img_names  = sorted(os.listdir(img_dir))
        self.mask_names = sorted(os.listdir(mask_dir))

        assert len(self.img_names) == len(self.mask_names), \
            f"Số ảnh ({len(self.img_names)}) và mask ({len(self.mask_names)}) không khớp!"

        print(f"[Dataset] Đã load {len(self.img_names)} mẫu từ '{img_dir}'")

    def __len__(self) -> int:
        """Trả về tổng số mẫu trong dataset."""
        return len(self.img_names)

    def __getitem__(self, idx: int):
        """
        Lấy một mẫu (ảnh + mask) theo chỉ số.

        Returns:
            image (Tensor): shape [1, H, W] hoặc [3, H, W], dtype float32
            mask  (Tensor): shape [1, H, W], dtype float32, giá trị {0, 1}
        """
        # ------------------------------------------------------------------ #
        # BƯỚC 1: ĐỌC ẢNH VÀ MASK
        # ------------------------------------------------------------------ #
        img_path  = os.path.join(self.img_dir,  self.img_names[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_names[idx])

        # Đọc ảnh dưới dạng grayscale (1 kênh) để khớp với bài báo U-Net
        # Nếu ảnh màu, đổi IMREAD_GRAYSCALE thành IMREAD_COLOR
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")
        if mask is None:
            raise FileNotFoundError(f"Không đọc được mask: {mask_path}")

        # ------------------------------------------------------------------ #
        # BƯỚC 2: RESIZE VỀ KÍCH THƯỚC CHUẨN
        # ------------------------------------------------------------------ #
        image = cv2.resize(image, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  (self.img_size, self.img_size),
                           interpolation=cv2.INTER_NEAREST)  # Nearest để không tạo giá trị trung gian

        # ------------------------------------------------------------------ #
        # BƯỚC 3: BINARIZE MASK
        # Mask chỉ nhận 2 giá trị: 0 (background) và 255 (foreground)
        # Ngưỡng 128 để phân biệt hai lớp
        # ------------------------------------------------------------------ #
        _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)

        # ------------------------------------------------------------------ #
        # BƯỚC 4: DATA AUGMENTATION (chỉ áp dụng khi training)
        # Theo bài báo: flip, rotation, elastic deformation
        # ------------------------------------------------------------------ #
        if self.augment:
            image, mask = self._augment(image, mask)

        # ------------------------------------------------------------------ #
        # BƯỚC 5: CHUYỂN VỀ FLOAT VÀ CHUẨN HÓA
        # ------------------------------------------------------------------ #
        # Chuẩn hóa ảnh về [0, 1]
        image = image.astype(np.float32) / 255.0

        # Chuẩn hóa mask về {0, 1}
        mask  = mask.astype(np.float32) / 255.0

        # ------------------------------------------------------------------ #
        # BƯỚC 6: THÊM CHIỀU KÊNH VÀ CHUYỂN SANG TENSOR
        # ------------------------------------------------------------------ #
        # np.expand_dims: (H, W) → (1, H, W)
        image = np.expand_dims(image, axis=0)
        mask  = np.expand_dims(mask,  axis=0)

        # Chuyển sang PyTorch tensor
        image = torch.from_numpy(image)   # float32
        mask  = torch.from_numpy(mask)    # float32

        return image, mask

    # ------------------------------------------------------------------ #
    # PHƯƠNG THỨC AUGMENTATION
    # ------------------------------------------------------------------ #

    def _augment(self, image: np.ndarray, mask: np.ndarray):
        """
        Áp dụng các phép tăng cường dữ liệu đồng bộ trên ảnh và mask.

        Các phép augmentation được sử dụng (theo bài báo):
          - Horizontal Flip (lật ngang)
          - Vertical Flip   (lật dọc)
          - Random Rotation (xoay ngẫu nhiên)
          - Elastic Deformation (biến dạng đàn hồi) — đặc trưng của bài báo

        QUAN TRỌNG: Mọi phép biến đổi đều áp dụng CÙNG THAM SỐ cho cả
        ảnh lẫn mask để đảm bảo sự đồng bộ.
        """
        # --- Lật ngang (50% xác suất) ---
        if random.random() > 0.5:
            image = cv2.flip(image, 1)  # 1 = lật ngang
            mask  = cv2.flip(mask,  1)

        # --- Lật dọc (50% xác suất) ---
        if random.random() > 0.5:
            image = cv2.flip(image, 0)  # 0 = lật dọc
            mask  = cv2.flip(mask,  0)

        # --- Xoay ngẫu nhiên ±15 độ (50% xác suất) ---
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            H, W  = image.shape[:2]
            center = (W // 2, H // 2)

            # Ma trận xoay
            M = cv2.getRotationMatrix2D(center, angle, scale=1.0)

            # Áp dụng cùng phép xoay cho ảnh và mask
            image = cv2.warpAffine(image, M, (W, H),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)
            mask  = cv2.warpAffine(mask,  M, (W, H),
                                   flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_REFLECT)

        # --- Elastic Deformation (50% xác suất) ---
        # Đây là kỹ thuật augmentation đặc trưng được đề xuất trong bài báo U-Net
        # Tạo ra các biến dạng co giãn giống như mô sinh học thực tế
        if random.random() > 0.5:
            image, mask = self._elastic_deform(image, mask)

        return image, mask

    def _elastic_deform(self, image: np.ndarray, mask: np.ndarray,
                        alpha: float = 34.0, sigma: float = 4.0):
        """
        Elastic Deformation theo bài báo U-Net.

        Theo bài báo (mục 2):
            "We generate smooth deformations using random displacement
            fields on a coarse 3×3 grid with random displacements sampled
            from a Gaussian distribution with σ=10 pixels."

        Thuật toán:
            1. Tạo trường displacement ngẫu nhiên (random noise)
            2. Làm mịn bằng Gaussian filter (tạo biến dạng mượt mà)
            3. Scale theo alpha
            4. Dùng trường displacement để remap (dịch chuyển) pixel

        Args:
            alpha (float): Cường độ biến dạng (càng lớn càng mạnh)
            sigma (float): Độ mịn của biến dạng (càng lớn càng mịn)
        """
        H, W = image.shape[:2]

        # Tạo trường displacement ngẫu nhiên cho cả x và y
        dx = np.random.uniform(-1, 1, (H, W)).astype(np.float32)
        dy = np.random.uniform(-1, 1, (H, W)).astype(np.float32)

        # Làm mịn bằng Gaussian blur → biến dạng mượt mà
        dx = cv2.GaussianBlur(dx, ksize=(0, 0), sigmaX=sigma) * alpha
        dy = cv2.GaussianBlur(dy, ksize=(0, 0), sigmaX=sigma) * alpha

        # Tạo bản đồ tọa độ mới sau khi biến dạng
        x, y = np.meshgrid(np.arange(W), np.arange(H))
        map_x = (x + dx).astype(np.float32)  # Tọa độ x mới
        map_y = (y + dy).astype(np.float32)  # Tọa độ y mới

        # Remap ảnh và mask theo tọa độ mới
        image_deformed = cv2.remap(image, map_x, map_y,
                                   interpolation=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)
        mask_deformed  = cv2.remap(mask,  map_x, map_y,
                                   interpolation=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_REFLECT)

        return image_deformed, mask_deformed


# =============================================================================
# HÀM TẠO DATALOADER
# =============================================================================

def get_dataloaders(train_img_dir: str,
                    train_mask_dir: str,
                    test_img_dir: str,
                    test_mask_dir: str,
                    img_size: int = 512,
                    batch_size: int = 2,
                    val_split: float = 0.15,
                    num_workers: int = 0,
                    seed: int = 42):
    """
    Tạo DataLoader cho tập train, validation và test.

    Args:
        train_img_dir   (str):   Thư mục ảnh train
        train_mask_dir  (str):   Thư mục mask train
        test_img_dir    (str):   Thư mục ảnh test
        test_mask_dir   (str):   Thư mục mask test
        img_size        (int):   Kích thước resize ảnh
        batch_size      (int):   Số ảnh trong một mini-batch
        val_split       (float): Tỉ lệ tập validation tách từ train (0.0–1.0)
        num_workers     (int):   Số worker song song để load data
        seed            (int):   Seed cho tính tái lập

    Returns:
        train_loader: DataLoader cho huấn luyện
        val_loader:   DataLoader cho kiểm tra validation
        test_loader:  DataLoader cho kiểm tra cuối
    """
    # ------------------------------------------------------------------ #
    # TẠO DATASET TRAIN (có augmentation) VÀ TEST (không augmentation)
    # ------------------------------------------------------------------ #
    full_train_dataset = SegmentationDataset(
        img_dir=train_img_dir,
        mask_dir=train_mask_dir,
        img_size=img_size,
        augment=True     # Bật augmentation cho train
    )

    test_dataset = SegmentationDataset(
        img_dir=test_img_dir,
        mask_dir=test_mask_dir,
        img_size=img_size,
        augment=False    # Không augmentation cho test
    )

    # ------------------------------------------------------------------ #
    # TÁCH TẬP VALIDATION TỪ TẬP TRAIN
    # ------------------------------------------------------------------ #
    n_total = len(full_train_dataset)
    n_val   = max(1, int(n_total * val_split))
    n_train = n_total - n_val

    # random_split đảm bảo tính ngẫu nhiên, seed để tái lập
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train_dataset, [n_train, n_val], generator=generator
    )

    print(f"[DataLoader] Train: {n_train} | Val: {n_val} | Test: {len(test_dataset)}")

    # ------------------------------------------------------------------ #
    # TẠO DATALOADER
    # ------------------------------------------------------------------ #
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,           # Xáo trộn dữ liệu mỗi epoch
        num_workers=num_workers,
        pin_memory=True,        # Tăng tốc nếu dùng GPU
        drop_last=True,         # Bỏ batch cuối nếu không đủ batch_size
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,          # Không cần xáo trộn khi validate
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,           # Mỗi lần test 1 ảnh để dễ visualize
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader


# =============================================================================
# KIỂM TRA NHANH
# =============================================================================
if __name__ == '__main__':
    # Thay bằng đường dẫn thực tế của bạn
    TRAIN_IMG  = r"D:\HOCMAY\Du lieu\train\imgs\\"
    TRAIN_MASK = r"D:\HOCMAY\Du lieu\train\labels\\"
    TEST_IMG   = r"D:\HOCMAY\Du lieu\test\imgs\\"
    TEST_MASK  = r"D:\HOCMAY\Du lieu\test\labels\\"

    train_loader, val_loader, test_loader = get_dataloaders(
        TRAIN_IMG, TRAIN_MASK, TEST_IMG, TEST_MASK,
        img_size=512, batch_size=2
    )

    # Lấy một batch để kiểm tra shape
    images, masks = next(iter(train_loader))
    print(f"Batch ảnh: {images.shape}   dtype: {images.dtype}")
    print(f"Batch mask: {masks.shape}   dtype: {masks.dtype}")
    print(f"Giá trị mask: min={masks.min():.2f}, max={masks.max():.2f}")
