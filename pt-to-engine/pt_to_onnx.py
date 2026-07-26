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
DEVICE = "cpu"

MODEL_NAME = "convnextv2_femto" 
PREFIX_PATH = "/home/fil/thanhpt/classification-deployment/pt-to-engine/weights"
CHECKPOINT_PATH = f"{PREFIX_PATH}/{MODEL_NAME}_plate_best.pth"

CLASSES = ['agencies', 'bussiness', 'diplomatic', 'military', 'personal']
NUM_CLASSES = len(CLASSES)

INPUT_PATH = "/home/fil/Hoang/train_model/classifi_plate_others/Final_Sorted_Plates_tmp/agencies/cam-e5b2a672_9_1778137105834.jpg"  # Thay đổi đường dẫn này để test với ảnh hoặc thư mục khác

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

# Load your custom trained or official PyTorch model
model = load_model()

# Create the ONNX export part 
output_onnx_path = "/home/fil/thanhpt/classification-deployment/pt-to-engine/weights/convnextv2_femto_plate.onnx"

# Create a dummy input tensor matching your expected input dimensions
dummy_input = torch.randn(1, 3, 224, 224, device="cpu")

# Start exporting
print("Start exporting from pt to onnx...")
torch.onnx.export(
    model,
    dummy_input,
    output_onnx_path,
    export_params=True,        # Store the trained parameter weights inside the ONNX file
    do_constant_folding=True,  # Optimize structural graph operations constant parameters
    input_names=["images"],   # Explicitly name your Triton input layer
    opset_version=17,
    dynamo=False,
    output_names=["output0"], # Explicitly name your Triton output layer
    dynamic_axes={             # Enable dynamic batching configurations
        "images": {0: "batch"},
        "output0": {0: "batch"}
    }
)


print("Export complete!")