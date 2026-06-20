# Hồi Quy Mật Độ Giao Thông Cho Camera Giám Sát


**Pipeline tổng quát:**

```
Thu thập ảnh       Gán nhãn điểm      Sinh density map     Huấn luyện        Đánh giá
(collect_data) ──► (LabelMe)      ──► (prepare_data)   ──► (train.py)    ──► (evaluate)
```


## Kiến trúc mô hình

```
Ảnh đầu vào (B × 3 × 512 × 288)
         │
         ▼
┌──────────────────────────────────────────┐
│  Backbone: MobileNetV4-Conv-Medium        │
│            (pretrained ImageNet)          │
│  → P2 (stride 8,  C=80 )                 │
│  → P3 (stride 16, C=160)                 │
│  → P4 (stride 32, C=960)                 │
└──────────────────────────────────────────┘
         │
         ▼
┌──────────────── Neck ────────────────────┐
│  P2 ──► Conv1×1 → BN → SiLU             │
│  P3 ──► Conv1×1 → BN → SiLU             │
│  P4 ──► ASPP (dilation 2,3,4)            │
│          + Strip Pooling                 │
│  [P2, P3, P4] ──► BiFPN × 4 lớp         │
└──────────────────────────────────────────┘
         │
         ▼
┌──────── AdaptiveScaleFusion ─────────────┐
│  Học trọng số mềm (Softmax) cho          │
│  từng pixel từ 3 tầng đặc trưng          │
└──────────────────────────────────────────┘
         │
         ▼
┌──────── Density Head ────────────────────┐
│  Dropout2D(0.2) → CBAM                   │
│  → Conv 256→128→64→1 → ReLU              │
└──────────────────────────────────────────┘
         │
         ▼
Bản đồ mật độ (B × 1 × 64 × 36)
```

## Kết quả

Đánh giá trên **4.320 ảnh kiểm thử**:

| Chỉ số | Giá trị |
|--------|---------|
| MAE    | 0.9172  |
| RMSE   | 1.6759  |


---

## Cấu trúc thư mục

```
├── model.py                   # Kiến trúc mô hình tổng thể
├── BiFPN.py                   # Module BiFPN (Bidirectional Feature Pyramid Network)
├── ASPP.py                    # Module ASPP + Strip Pooling
├── attention_density_head.py  # CBAM, AttentionDensityHead, AdaptiveScaleFusion
├── dataset.py                 # PyTorch Dataset
├── image.py                   # Load ảnh và ground truth density map
├── train.py                   # Huấn luyện, validation, checkpoint, early stopping
├── collect_data.ipynb         # Thu thập ảnh từ camera giao thông trực tiếp
├── prepare_data.ipynb         # Gán nhãn, sinh density map, xuất train/val JSON
└── evaluate.ipynb             # Tính MAE/RMSE, vẽ scatter plot, error histogram
```

**Thư mục sinh ra trong quá trình chạy:**

```
├── checkpoint/                # Checkpoint mỗi epoch (checkpoint_<task>.pth)
├── model/                     # Best model (model_best_<task>.pth)
├── history/                   # Lịch sử huấn luyện JSON (training_history_<task>.json)
```

---

## Cài đặt

**Yêu cầu:** Python ≥ 3.9, CUDA ≥ 11.8

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Cài PyTorch với CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Cài các thư viện còn lại
pip install timm h5py opencv-python pillow numpy scipy

# Dành cho thu thập dữ liệu
pip install requests pytz

# Dành cho TensorBoard
pip install tensorboard
```

---

## Thu thập dữ liệu

Script `collect_data.ipynb` tự động lấy ảnh từ API camera công khai của Cổng Thông tin Giao thông TP.HCM.

### Danh sách 18 camera (Phường Bến Thành)

| Tên vị trí | Camera ID |
|---|---|
| NamKyKhoiNghia-HamNghi | 662b85bf1afb9c00172dd149 |
| NutgiaoQuachThiTrang1 | 662b862a1afb9c00172dd1ff |
| NutgiaoQuachThiTrang2 | 662b85031afb9c00172dd0dc |
| LeLai-PhanChuTrinh | 65e0552f6b18080018db6647 |
| LeLai-PhamHongThai | 662b7d8a1afb9c00172dc71f |
| NguyenThiNghia-LeLai | 662b85f51afb9c00172dd1c2 |
| NgasauPhuDong | 5deb576d1dc17d7c5515ad0c |
| NgasauPhuDong2 | 662b80b91afb9c00172dcb5b |
| CMT8-BuiThiXuan | 662b7ce71afb9c00172dc676 |
| SuongNguyetAnh-So12 | 662b80e81afb9c00172dcbec |
| CMT8-NguyenThiMinhKhai | 5deb576d1dc17d7c5515ad10 |
| NguyenThiMinhKhai-BaHuyenThanhQuang | 6623e43e6f998a001b2522cb |
| NguyenThiMinhKhai-TruongDinh | 5deb576d1dc17d7c5515ad0f |
| NKKN-NguyenThiMinhKhai1 | 58af8eb2bd82540010390c30 |
| NKKN-NguyenThiMinhKhai2 | 58b5752e17139d0010f35d5f |
| NKKN-NguyenDu | 662b7f251afb9c00172dc8bc |
| NKKN-LyTuTrong | 5deb576d1dc17d7c5515ad0b |
| NguyenThiMinhKhai-TonThatTung | 6623e5066f998a001b252317 |

### Cơ chế thu thập

- Chạy trong khung giờ **06:00 – 18:00** (múi giờ `Asia/Ho_Chi_Minh`), ngoài giờ tự động chờ.
- Mỗi **30 phút** kích hoạt một phiên thu thập mới — ảnh lưu vào thư mục con đặt theo giờ (ví dụ `Data/06_00/`, `Data/06_30/`).
- Trong mỗi phiên, các camera được quét lần lượt theo kiểu **round-robin**. Mỗi camera thu đủ **100 ảnh** thì dừng.
- Giữa mỗi vòng quét có độ trễ **12 giây** để tránh quá tải server.
- Tên file ảnh bao gồm timestamp và số thứ tự: `YYYYMMDD_HHMMSS_NNN.png`.

### Cấu trúc thư mục sau khi thu thập

```
Data/
├── 06_00/
│   ├── NamKyKhoiNghia-HamNghi/
│   │   ├── 20250601_060015_001.png
│   │   ├── 20250601_060027_002.png
│   │   └── ... (100 ảnh)
│   ├── LeLai-PhanChuTrinh/
│   └── ...  (18 camera)
├── 06_30/
├── 07_00/
└── ...
```

## Chuẩn bị dữ liệu

### Bước 1 — Gán nhãn

Ảnh được gán nhãn **điểm** (point annotation) bằng [LabelMe](https://labelme.io/): mỗi phương tiện được đánh dấu bằng một điểm tại vị trí trung tâm. Không cần vẽ bounding box.

### Bước 2 — Sinh density map

Chạy `prepare_data.ipynb` để chuyển annotation điểm thành bản đồ mật độ liên tục bằng **Geometry-Adaptive Gaussian Kernel**:

Kết quả lưu dưới dạng file `.h5`.

### Bước 3 — Xuất JSON

Notebook xuất `train.json` và `val.json` — mỗi file là danh sách đường dẫn tới ảnh, dùng trực tiếp để khởi tạo `DatasetImage`.

### Cấu trúc dữ liệu sau khi chuẩn bị

```
data/
├── images/
│   ├── NamKyKhoiNghia-HamNghi/
│   │   ├── 20250601_060015_001.jpg
│   │   └── ...
│   └── <tên_camera>/
└── ground_truth/
    ├── NamKyKhoiNghia-HamNghi/
    │   ├── 20250601_060015_001.h5  
    │   └── ...
    └── <tên_camera>/
```

### Xử lý ground truth trong quá trình load (`image.py`)

1. Đọc file `.h5`, lấy mảng `density` gốc kích thước `(H, W)`.
2. Resize ảnh đầu vào về `(512 × 288)`.
3. Resize density map về kích thước đầu ra mô hình `(64 × 36)` bằng.
4. Bảo toàn tổng số phương tiện.
5. Trả về tensor shape `(1, 64, 36)`.

---

## Huấn luyện

### Chạy huấn luyện

```python
from train import train_model

train_model(
    train_json     = 'path/to/train.json',
    val_json       = 'path/to/val.json',
    pre_checkpoint = None,        # None để train mới; đường dẫn .pth để train tiếp
    gpu            = '0',
    task           = 'task1',     # Tên định danh, dùng để đặt tên file checkpoint/history
    epochs         = 400,
    batch_size     = 8,
    lr             = 1e-4,
    workers        = 4,
)
```

### Cấu hình mặc định

| Thành phần | Giá trị |
|---|---|
| Optimizer | AdamW, weight_decay=5e-4 |
| Loss | SmoothL1Loss (Huber Loss), reduction='sum' |
| Scheduler | ReduceLROnPlateau, factor=0.5, patience=10 |
| Early Stopping | patience=30, min_delta=0.01 |
| Gradient Clipping | max_norm=10.0 |
| Augmentation | Normalize (ImageNet mean/std) |

### Tiếp tục từ checkpoint

```python
train_model(
    train_json     = 'path/to/train.json',
    val_json       = 'path/to/val.json',
    pre_checkpoint = '../checkpoint/checkpoint_task1.pth',
    task           = 'task1',
)
```

Checkpoint lưu đầy đủ: trọng số mô hình, trạng thái optimizer, scheduler, epoch hiện tại và best MAE.

### File được sinh ra

| File | Mô tả |
|---|---|
| `../checkpoint/checkpoint_<task>.pth` | Checkpoint mới nhất, cập nhật mỗi epoch |
| `../model/model_best_<task>.pth` | Checkpoint có MAE thấp nhất trên tập val |
| `../history/training_history_<task>.json` | Lịch sử loss/MAE/LR theo từng epoch |

---

## Đánh giá & Trực quan hóa

### Tính MAE và RMSE

Chạy `evaluate.ipynb` — notebook tự động load `model_best_<task>.pth` và tính:

- **MAE** (Mean Absolute Error): `mean(|pred_count - gt_count|)`
- **RMSE** (Root Mean Square Error): `sqrt(mean((pred_count - gt_count)²))`

Kèm theo scatter plot (predicted vs. ground truth) và error histogram.

### `dataset.py` & `image.py` — Dataset và Data Loading

`DatasetImage` kế thừa `torch.utils.data.Dataset`:

- Nhận vào danh sách đường dẫn ảnh (từ `train.json` / `val.json`).
- Hỗ trợ shuffle ngẫu nhiên khi khởi tạo.
- Gọi `load_data()` từ `image.py` để lấy ảnh và density map tương ứng.
- Áp dụng `transforms` (Normalize theo chuẩn ImageNet).

`load_data()` (`image.py`):

- Resize ảnh về `(512 × 288)`.
- Đọc ground truth `.h5`, resize density map về `(64 × 36)`, bảo toàn tổng số phương tiện.
- Trả về `(PIL.Image, np.ndarray shape (1, 64, 36))`.

---

### `train.py` — Huấn luyện

Gồm các thành phần:

- **`train_model()`**: điều phối toàn bộ vòng lặp epoch, lưu checkpoint, ghi history.
- **`train_epoch()`**: forward + backward + gradient clipping + cập nhật tham số.
- **`validate_epoch()`**: tính MAE trên tập val bằng `torch.no_grad()`.
- **`EarlyStopping`**: dừng sớm nếu MAE không cải thiện sau `patience` epoch.
- **`AverageMeter`**: theo dõi giá trị trung bình, min, max trong epoch.

---

## Nhóm thực hiện

| Họ và tên | MSSV |
|-----------|------|
| Lê Phú Vinh | 52300169 |
| Tôn Thất Thông | 52300160 |
| Lương Lê Nhân Trí | 52300164 |

**Giảng viên hướng dẫn:** ThS. Nguyễn Thành An  
**Đơn vị:** Khoa Công nghệ Thông tin — Trường Đại học Tôn Đức Thắng, 2026
