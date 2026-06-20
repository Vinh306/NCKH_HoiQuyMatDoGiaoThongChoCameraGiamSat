from PIL import Image
import numpy as np
import h5py
import cv2

# HÀM MỚI (DÀNH CHO 1 LỚP: GỘP CHUNG TẤT CẢ PHƯƠNG TIỆN)
def load_data(img_path, train=True, target_size=(512, 288)):
    img = Image.open(img_path).convert('RGB')
    
    # Resize ảnh
    img = img.resize(target_size, Image.BILINEAR)
    
    # ground truth
    gt_path = img_path.replace('.jpg','.h5').replace('images','ground_truth')
    
    try:
        with h5py.File(gt_path, 'r') as gt_file:
            # Đọc duy nhất key 'density' đã được gộp từ lúc prepare_data
            gt = np.asarray(gt_file['density'])
    except:
        # Nếu không tìm thấy file hoặc lỗi, trả về mảng 0
        gt = np.zeros((target_size[1], target_size[0]), dtype=np.float32)
    
    # Kích thước output của mô hình (1/8 so với input)
    out_w, out_h = target_size[0] // 8, target_size[1] // 8
    
    # Tính tổng số lượng ban đầu
    original_count = np.sum(gt)
    
    # Resize ground truth về kích thước output của model
    gt_resized = cv2.resize(gt, (out_w, out_h), interpolation=cv2.INTER_AREA)
    
    # Scale lại để bảo toàn tổng số xe (tích phân mật độ)
    new_count = np.sum(gt_resized)
    if original_count > 0 and new_count > 0:
        scale_factor = original_count / new_count
        gt_resized = gt_resized * scale_factor
    else:
        gt_resized = np.zeros((out_h, out_w), dtype=np.float32)
    
    # Trả về dạng (1, H, W) khớp với output của SimpleModel
    target = gt_resized[np.newaxis, :, :]
    
    return img, target
