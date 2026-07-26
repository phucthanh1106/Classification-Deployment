import os
import time # Thêm thư viện đo thời gian
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
import timm

# =========================
# 1. CONFIGURATION
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "convnextv2_femto" 
CHECKPOINT_PATH = f"{MODEL_NAME}_plate_best.pth"

CLASSES = ['agencies', 'bussiness', 'diplomatic', 'military', 'personal']
NUM_CLASSES = len(CLASSES)

INPUT_PATH = "/home/fil/thanhpt/classification-deployment/pt-to-engine/data/bien-trang.jpg"  # Thay đổi đường dẫn này để test với ảnh hoặc thư mục khác

# =========================
# 2. TỰ ĐỘNG CẤU HÌNH THEO MODEL
# =========================
if MODEL_NAME == "efficientnet_b0":
    IMG_SIZE = 224
elif MODEL_NAME == "efficientnet_v2_s":
    IMG_SIZE = 384
elif MODEL_NAME in ["convnextv2_femto", "convnextv2_atto", "convnextv2_nano", "convnextv2_tiny"]:
    IMG_SIZE = 224 
else:
    raise ValueError(f"Chưa cấu hình khởi tạo cho model: {MODEL_NAME}")


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================
# 3. HÀM KHỞI TẠO VÀ TẢI WEIGHTS
# =========================
def load_model():
    print(f"[*] Đang khởi tạo mô hình {MODEL_NAME.upper()} trên {DEVICE}...")
    
    if MODEL_NAME in ["convnextv2_femto", "convnextv2_atto", "convnextv2_nano", "convnextv2_tiny"]:
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
    elif MODEL_NAME == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    elif MODEL_NAME == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Không tìm thấy file weights: {CHECKPOINT_PATH}")
        
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() 
    
    return model

# =========================
# 4. HÀM CHẠY SUY LUẬN
# =========================
def predict(model, input_path):
    image_paths = []
    
    if os.path.isfile(input_path):
        image_paths.append(input_path)
    elif os.path.isdir(input_path):
        valid_exts = (".jpg", ".jpeg", ".png", ".webp")
        image_paths = [os.path.join(input_path, f) for f in os.listdir(input_path) if f.lower().endswith(valid_exts)]
    else:
        print(f"[LỖI] Đường dẫn không tồn tại: {input_path}")
        return

    total_images = len(image_paths)
    if total_images == 0:
        print(f"[CẢNH BÁO] Không tìm thấy ảnh nào trong: {input_path}")
        return

    print(f"[*] Bắt đầu dự đoán cho {total_images} ảnh...\n")
    print("-" * 60)

    processed_count = 0
    
    # Bắt đầu đếm giờ (Chỉ tính thời gian inference, không tính thời gian load model)
    start_time = time.time()

    with torch.no_grad():
        for img_path in image_paths:
            try:
                img = Image.open(img_path).convert("RGB")
                tensor = transform(img).unsqueeze(0).to(DEVICE)
                
                outputs = model(tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                conf, predicted_idx = torch.max(probs, 1)
                
                predicted_class = CLASSES[predicted_idx.item()]
                confidence = conf.item() * 100
                file_name = os.path.basename(img_path)
                
                print(f"File: {file_name:<20} | Class: {predicted_class:<12} | Conf: {confidence:.1f}%")
                
                processed_count += 1
                
            except Exception as e:
                print(f"[LỖI] Bỏ qua ảnh {os.path.basename(img_path)} do lỗi: {e}")
                
    # Kết thúc đếm giờ
    end_time = time.time()
    
    print("-" * 60)
    
    # Tính toán các chỉ số hiệu năng
    if processed_count > 0:
        total_time = end_time - start_time
        time_per_image = total_time / processed_count
        fps = processed_count / total_time
        
        print("\n[*] THỐNG KÊ HIỆU NĂNG (PERFORMANCE METRICS):")
        print(f" - Thiết bị        : {DEVICE.upper()}")
        print(f" - Tổng ảnh xử lý  : {processed_count}/{total_images} ảnh")
        print(f" - Tổng thời gian  : {total_time:.4f} giây")
        print(f" - Thời gian/1 ảnh : {time_per_image:.4f} giây (tương đương {(time_per_image * 1000):.2f} ms)")
        print(f" - Tốc độ ước tính : {fps:.2f} FPS")
        
    print("\n[*] Hoàn tất suy luận!")

# =========================
# 5. THỰC THI
# =========================
if __name__ == "__main__":
    model = load_model()
    predict(model, INPUT_PATH)