# U-Net: Phân đoạn ảnh y tế — Cài đặt từ bài báo gốc

Cài đặt lại kiến trúc **U-Net** bằng **PyTorch**, bám sát bài báo gốc:
> Ronneberger, O., Fischer, P., & Brox, T. (2015). **"U-Net: Convolutional Networks for Biomedical Image Segmentation"**. MICCAI 2015.

---

## 📁 Cấu trúc thư mục

```
CODE/
├── config.py          # ⚙️  Cấu hình tập trung (hyperparameter, đường dẫn)
├── model.py           # 🧠  Kiến trúc U-Net (Encoder, Decoder, Skip Connections)
├── dataset.py         # 📦  Dataset + Data Augmentation (Elastic Deformation)
├── losses.py          # 📉  Hàm Loss (BCE, Dice, BCE+Dice, Weighted BCE)
├── metrics.py         # 📊  Metrics (Dice, IoU, Accuracy, Precision, Recall)
├── trainer.py         # 🏋️  Vòng lặp huấn luyện + EarlyStopping + Checkpoint
├── visualize.py       # 🖼️  Visualize kết quả và biểu đồ
├── train.py           # ▶️  Script chính để huấn luyện
├── predict.py         # 🔮  Script dự đoán với model đã huấn luyện
└── requirements.txt   # 📋  Danh sách thư viện
```

---

## 🏗️ Kiến trúc U-Net

```
Input (1×512×512)
    │
[DoubleConv 64]   ───────────────────────────── skip1
[MaxPool 2×2]                                       │
[DoubleConv 128]  ──────────────────────── skip2    │
[MaxPool 2×2]                                  │    │
[DoubleConv 256]  ──────────────────── skip3   │    │
[MaxPool 2×2]                              │   │    │
[DoubleConv 512]  ────────────── skip4     │   │    │
[MaxPool 2×2]                      │       │   │    │
[DoubleConv 1024]  (Bottleneck)    │       │   │    │
[UpConv + cat(skip4) + DC 512] ───┘       │   │    │
[UpConv + cat(skip3) + DC 256] ───────────┘   │    │
[UpConv + cat(skip2) + DC 128] ───────────────┘    │
[UpConv + cat(skip1) + DC 64]  ────────────────────┘
[Conv 1×1 → 1 class]
    │
Output (1×512×512)
```

---

## 🚀 Cách chạy

### 1. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### 2. Cấu hình đường dẫn

Mở `config.py` và điều chỉnh `BASE_DIR`:

```python
BASE_DIR = r"D:\HOCMAY"   # Thay bằng đường dẫn của bạn
```

### 3. Huấn luyện model

```bash
python train.py
```

Kết quả được lưu vào:
- `checkpoints/best_model.pth` — Model tốt nhất
- `outputs/training_curves_*.png` — Biểu đồ loss/metric
- `outputs/predictions_*.png` — Visualize kết quả
- `logs/results_*.json` — Log đầy đủ

### 4. Dự đoán với model đã huấn luyện

```bash
# Dự đoán một ảnh đơn
python predict.py --image path/to/image.png

# Dự đoán toàn bộ thư mục
python predict.py --folder path/to/folder/

# Chỉ định checkpoint và ngưỡng
python predict.py --image img.png --checkpoint checkpoints/best_model.pth --threshold 0.5
```

---

## 📋 Các tham số chính (config.py)

| Tham số | Giá trị mặc định | Bài báo gốc | Mô tả |
|---------|-----------------|-------------|-------|
| `BATCH_SIZE` | 2 | 1 | Số ảnh/batch |
| `LEARNING_RATE` | 1e-3 | — | Learning rate |
| `OPTIMIZER` | `'adam'` | `'sgd'` | Optimizer |
| `MOMENTUM` | 0.99 | **0.99** | Momentum SGD |
| `WEIGHT_DECAY` | 5e-4 | **5e-4** | L2 regularization |
| `BASE_FEATURES` | 64 | **64** | Số filter tầng đầu |
| `BILINEAR_UP` | False | **False** | Bilinear hay ConvTranspose |
| `LOSS_FUNCTION` | `'bce_dice'` | `'bce'` | Hàm loss |
| `WMAP_W0` | 10.0 | **10** | Hệ số weight map |
| `WMAP_SIGMA` | 5.0 | **5** | Sigma weight map |
| `ELASTIC_ALPHA` | 34.0 | — | Cường độ Elastic Deform |

---

## 📖 Các điểm bám sát bài báo gốc

| Thành phần | Bài báo | Cài đặt trong code |
|------------|---------|-------------------|
| Khối conv cơ bản | 2× Conv 3×3 + ReLU | `DoubleConv` trong `model.py` |
| Downsampling | MaxPool 2×2 | `EncoderBlock` |
| Upsampling | Up-Convolution (ConvTranspose2d) | `DecoderBlock` |
| Skip connection | Crop + Concatenate | `DecoderBlock.forward()` |
| Output layer | Conv 1×1 | `UNet.output_conv` |
| Augmentation | Elastic Deformation | `dataset.py::_elastic_deform()` |
| Weight map | w(x) = wc + w0·exp(...) | `losses.py::compute_weight_map()` |
| Optimizer | SGD, momentum=0.99 | `config.py` (OPTIMIZER='sgd') |
| Weight decay | 5e-4 | `Config.WEIGHT_DECAY` |

---

## 📊 Cấu trúc dữ liệu

```
Du lieu/
├── train/
│   ├── imgs/      ← Ảnh training  (frame_0001.png ... frame_0030.png)
│   └── labels/    ← Mask training (frame_0001.png ... frame_0030.png)
└── test/
    ├── imgs/      ← Ảnh test
    └── labels/    ← Mask test
```

---

## 📚 Tham khảo

- **Bài báo gốc**: [arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)
- **PyTorch docs**: [pytorch.org](https://pytorch.org)
