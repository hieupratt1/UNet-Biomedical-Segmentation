"""
=============================================================================
model.py — Kiến trúc U-Net (Bám sát bài báo gốc)
=============================================================================

Tài liệu tham khảo:
    Ronneberger, O., Fischer, P., & Brox, T. (2015).
    "U-Net: Convolutional Networks for Biomedical Image Segmentation"
    MICCAI 2015. https://arxiv.org/abs/1505.04597

Kiến trúc tổng quan:
    - Encoder (Contracting Path): Trích xuất đặc trưng, giảm không gian dần
    - Bottleneck: Điểm giữa sâu nhất của mạng
    - Decoder (Expansive Path): Phục hồi độ phân giải không gian
    - Skip Connections: Nối thông tin từ encoder sang decoder (đặc trưng toàn cục + cục bộ)
    - Output Layer: Conv 1x1 tạo ra bản đồ phân đoạn cuối cùng

Sơ đồ kiến trúc (theo Figure 1 của bài báo):
    Input (1×572×572)
        │
    [DoubleConv 64]  ──────────────────────────────────────┐  skip1
    [MaxPool 2×2]                                           │
    [DoubleConv 128] ──────────────────────────────────┐   │  skip2
    [MaxPool 2×2]                                       │   │
    [DoubleConv 256] ──────────────────────────────┐   │   │  skip3
    [MaxPool 2×2]                                   │   │   │
    [DoubleConv 512] ──────────────────────────┐   │   │   │  skip4
    [MaxPool 2×2]                               │   │   │   │
    [DoubleConv 1024] (Bottleneck)              │   │   │   │
    [UpConv + cat(skip4) + DoubleConv 512] ─────┘   │   │   │
    [UpConv + cat(skip3) + DoubleConv 256] ─────────┘   │   │
    [UpConv + cat(skip2) + DoubleConv 128] ─────────────┘   │
    [UpConv + cat(skip1) + DoubleConv 64]  ─────────────────┘
    [Conv 1×1 → num_classes]
        │
    Output (num_classes × H × W)
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# KHỐI CƠ BẢN: HAI TẦNG CONV LIÊN TIẾP
# =============================================================================

class DoubleConv(nn.Module):
    """
    Khối "Double Convolution" — khối cơ bản của U-Net.

    Theo bài báo (mục 2, Architecture):
        Mỗi bước trong Contracting Path gồm 2 tầng Conv 3×3 không padding,
        mỗi tầng được theo sau bởi ReLU.
        Ở đây ta thêm BatchNorm để ổn định quá trình huấn luyện
        (không có trong bài báo gốc nhưng là thực hành tốt hiện đại).

    Cấu trúc:
        Conv2d(in_ch → out_ch, 3×3) → BatchNorm2d → ReLU
        Conv2d(out_ch → out_ch, 3×3) → BatchNorm2d → ReLU

    Lưu ý về padding:
        - Bài báo gốc dùng UNPADDED (valid convolution): output nhỏ hơn input
        - Ở đây dùng padding=1 (same convolution): giữ nguyên kích thước
          → Giúp tránh phải crop feature map khi nối skip connection
    """

    def __init__(self, in_channels: int, out_channels: int):
        """
        Args:
            in_channels  (int): Số kênh đầu vào
            out_channels (int): Số kênh đầu ra (số filter)
        """
        super(DoubleConv, self).__init__()

        self.double_conv = nn.Sequential(
            # --- Tầng Conv thứ nhất ---
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            # BatchNorm: chuẩn hoá output trước khi đưa vào ReLU
            # bias=False khi dùng BatchNorm vì BatchNorm đã có tham số beta
            nn.BatchNorm2d(out_channels),
            # ReLU: hàm kích hoạt phi tuyến
            nn.ReLU(inplace=True),

            # --- Tầng Conv thứ hai ---
            nn.Conv2d(out_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): shape [B, in_channels, H, W]
        Returns:
            Tensor: shape [B, out_channels, H, W]
        """
        return self.double_conv(x)


# =============================================================================
# ENCODER — CONTRACTING PATH (ĐƯỜNG CO THEO BÀI BÁO)
# =============================================================================

class EncoderBlock(nn.Module):
    """
    Một bước trong Contracting Path của U-Net.

    Theo bài báo (mục 2):
        "The contracting path follows the typical architecture of a
        convolutional network. It consists of the repeated application of
        two 3×3 convolutions, each followed by a ReLU and a 2×2 max pooling
        operation with stride 2 for downsampling."

    Cấu trúc:
        MaxPool2d(2×2) → DoubleConv

    Kết quả:
        - feature_map: trước khi MaxPool, dùng cho skip connection
        - output:      sau MaxPool + DoubleConv, truyền xuống encoder tiếp
    """

    def __init__(self, in_channels: int, out_channels: int):
        super(EncoderBlock, self).__init__()

        # MaxPool 2×2: giảm kích thước không gian đi một nửa
        # stride mặc định bằng kernel_size khi không chỉ định
        self.pool = nn.MaxPool2d(kernel_size=2)

        # Hai tầng conv liên tiếp
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): feature map từ bước trên
        Returns:
            Tensor: feature map sau khi pool và conv
        """
        x = self.pool(x)
        x = self.conv(x)
        return x


# =============================================================================
# DECODER — EXPANSIVE PATH (ĐƯỜNG MỞ RỘNG THEO BÀI BÁO)
# =============================================================================

class DecoderBlock(nn.Module):
    """
    Một bước trong Expansive Path của U-Net.

    Theo bài báo (mục 2):
        "Every step in the expansive path consists of an upsampling of the
        feature map followed by a 2×2 convolution ('up-convolution') that
        halves the number of feature channels, a concatenation with the
        correspondingly cropped feature map from the contracting path,
        and two 3×3 convolutions, each followed by a ReLU."

    Cấu trúc:
        UpConv(2×2) → Concatenate(skip_connection) → DoubleConv

    UpConv:
        Ta dùng ConvTranspose2d (học được) thay vì bilinear upsampling đơn giản.
        ConvTranspose2d bám sát bài báo gốc hơn vì nó là "up-convolution" có
        tham số học được.
    """

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False):
        """
        Args:
            in_channels  (int):  Số kênh đầu vào (bao gồm cả sau khi cat skip)
            out_channels (int):  Số kênh đầu ra
            bilinear     (bool): Nếu True → dùng bilinear upsample + Conv
                                 Nếu False → dùng ConvTranspose2d (bài báo gốc)
        """
        super(DecoderBlock, self).__init__()

        if bilinear:
            # Phương án 1: Bilinear upsample (nhanh, không có tham số)
            # sau đó dùng Conv để giảm số kênh
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(in_channels, in_channels // 2, kernel_size=1),
            )
        else:
            # Phương án 2: Transposed Convolution (bài báo gốc — "up-convolution")
            # Tăng kích thước không gian lên 2× và giảm số kênh xuống một nửa
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                         kernel_size=2, stride=2)

        # Hai tầng Conv sau khi nối skip connection
        # in_channels (sau cat): in_channels//2 (từ up) + in_channels//2 (từ skip) = in_channels
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x    (Tensor): feature map từ bước decoder phía dưới
            skip (Tensor): feature map tương ứng từ encoder (skip connection)
        Returns:
            Tensor: feature map sau khi upsample, concat và conv
        """
        # Bước 1: Upsample (tăng kích thước không gian lên 2×)
        x = self.up(x)

        # Bước 2: Xử lý sai lệch kích thước do phép conv không padding
        # Nếu kích thước x và skip không khớp, pad x để khớp với skip
        # (Trong bài báo gốc họ crop skip, ở đây ta pad x — kết quả tương đương)
        diff_H = skip.shape[2] - x.shape[2]
        diff_W = skip.shape[3] - x.shape[3]

        # F.pad: (left, right, top, bottom)
        x = F.pad(x, [diff_W // 2, diff_W - diff_W // 2,
                       diff_H // 2, diff_H - diff_H // 2])

        # Bước 3: Nối skip connection dọc theo chiều kênh (dim=1)
        # Đây là điểm cốt lõi của U-Net: kết hợp thông tin đặc trưng từ
        # encoder (vị trí cục bộ, chi tiết) với thông tin từ decoder (ngữ nghĩa)
        x = torch.cat([skip, x], dim=1)

        # Bước 4: Hai tầng Conv + ReLU
        x = self.conv(x)

        return x


# =============================================================================
# U-NET HOÀN CHỈNH
# =============================================================================

class UNet(nn.Module):
    """
    Mạng U-Net hoàn chỉnh theo bài báo:
        "U-Net: Convolutional Networks for Biomedical Image Segmentation"
        Ronneberger et al., MICCAI 2015.

    Số kênh mặc định (theo bài báo):
        Encoder: 1 → 64 → 128 → 256 → 512
        Bottleneck:        512 → 1024
        Decoder: 1024 → 512 → 256 → 128 → 64
        Output:   64 → num_classes (qua Conv 1×1)

    Args:
        in_channels  (int):  Số kênh ảnh đầu vào (1 cho grayscale, 3 cho RGB)
        num_classes  (int):  Số lớp đầu ra (1 cho nhị phân, N cho đa lớp)
        bilinear     (bool): Dùng bilinear upsample hay ConvTranspose2d
        base_features (int): Số filter của tầng đầu tiên (default=64 theo bài báo)
    """

    def __init__(self,
                 in_channels: int = 1,
                 num_classes: int = 1,
                 bilinear: bool = False,
                 base_features: int = 64):
        super(UNet, self).__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.bilinear = bilinear
        f = base_features  # Viết tắt cho tiện

        # ------------------------------------------------------------------ #
        # ENCODER — CONTRACTING PATH
        # ------------------------------------------------------------------ #

        # Bước đầu tiên: chỉ có DoubleConv, chưa MaxPool
        # Input → 64 feature maps  (theo bài báo: 1ch → 64ch)
        self.enc1 = DoubleConv(in_channels, f)         # 1 → 64

        # Các bước tiếp theo: MaxPool → DoubleConv
        self.enc2 = EncoderBlock(f,     f * 2)          # 64 → 128
        self.enc3 = EncoderBlock(f * 2, f * 4)          # 128 → 256
        self.enc4 = EncoderBlock(f * 4, f * 8)          # 256 → 512

        # ------------------------------------------------------------------ #
        # BOTTLENECK — ĐÁY CỦA CHỮ "U"
        # ------------------------------------------------------------------ #
        # Tầng sâu nhất, không có skip connection
        self.bottleneck = EncoderBlock(f * 8, f * 16)   # 512 → 1024

        # ------------------------------------------------------------------ #
        # DECODER — EXPANSIVE PATH
        # ------------------------------------------------------------------ #
        # Mỗi bước: UpConv → Concatenate skip → DoubleConv
        self.dec4 = DecoderBlock(f * 16, f * 8, bilinear)   # 1024 → 512
        self.dec3 = DecoderBlock(f * 8,  f * 4, bilinear)   # 512  → 256
        self.dec2 = DecoderBlock(f * 4,  f * 2, bilinear)   # 256  → 128
        self.dec1 = DecoderBlock(f * 2,  f,     bilinear)   # 128  → 64

        # ------------------------------------------------------------------ #
        # OUTPUT LAYER — CONV 1×1
        # ------------------------------------------------------------------ #
        # Theo bài báo (mục 2):
        #   "At the final layer a 1×1 convolution is used to map each
        #    64-component feature vector to the desired number of classes."
        self.output_conv = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass qua toàn bộ U-Net.

        Args:
            x (Tensor): Ảnh đầu vào, shape [B, in_channels, H, W]
        Returns:
            Tensor: Logit đầu ra, shape [B, num_classes, H, W]
                    (chưa qua Sigmoid/Softmax — áp dụng trong loss function)
        """
        # ========== ENCODER ==========
        s1 = self.enc1(x)           # Skip 1: [B, 64, H, W]
        s2 = self.enc2(s1)          # Skip 2: [B, 128, H/2, W/2]
        s3 = self.enc3(s2)          # Skip 3: [B, 256, H/4, W/4]
        s4 = self.enc4(s3)          # Skip 4: [B, 512, H/8, W/8]

        # ========== BOTTLENECK ==========
        bn = self.bottleneck(s4)    # [B, 1024, H/16, W/16]

        # ========== DECODER ==========
        # Mỗi bước: upsample + nối skip từ encoder tương ứng
        d4 = self.dec4(bn, s4)      # [B, 512, H/8, W/8]
        d3 = self.dec3(d4, s3)      # [B, 256, H/4, W/4]
        d2 = self.dec2(d3, s2)      # [B, 128, H/2, W/2]
        d1 = self.dec1(d2, s1)      # [B, 64, H, W]

        # ========== OUTPUT ==========
        out = self.output_conv(d1)  # [B, num_classes, H, W]

        return out

    def count_parameters(self) -> int:
        """Đếm tổng số tham số học được trong mạng."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# KIỂM TRA NHANH
# =============================================================================
if __name__ == '__main__':
    # Tạo model với tham số mặc định (bám sát bài báo)
    model = UNet(in_channels=1, num_classes=1)
    print(f"Tổng số tham số: {model.count_parameters():,}")

    # Test forward pass với ảnh giả 1 kênh (grayscale), kích thước 572×572
    dummy = torch.randn(1, 1, 572, 572)
    out = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")
    # Output phải là [1, 1, 572, 572]
