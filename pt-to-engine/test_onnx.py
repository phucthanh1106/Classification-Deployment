from ultralytics import YOLO
from PIL import Image
from torchvision import transforms, models
import torch

IMG_SIZE = 224
img_path = "/home/fil/thanhpt/classification-deployment/pt-to-engine/data/bien-vang.jpg"

CLASSES = ['agencies', 'bussiness', 'diplomatic', 'military', 'personal']

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Preprocess the image
img = Image.open(img_path).convert("RGB")
tensor = transform(img).unsqueeze(0) # Add a batch dimension
# print(transforms.ToTensor(img))


# if torch.cuda.is_available():
#     tensor = tensor.cuda()

# 1. Load the compiled ONNX model graph architecture
# The YOLO class handles ONNX runtimes natively under the hood
model = YOLO("/home/fil/thanhpt/classification-deployment/pt-to-engine/weights/model.onnx", task="classify")

# 2. Run inference on your target image matrix target asset
# If it's a classification model, it reads the spatial global pooling fields
results = model.predict(
   source=img_path,
   device=0,      # Force CUDA GPU execution (use 'cpu' if hardware isn't bound)
   save=True,     # Tells YOLO to draw annotations and dump the file to disk
   imgsz=[224,224],     # Explicitly make the image size to be 224*224 since ultralytics default to 640*640
)

# results[0] is the result for the first image
probs = results[0].probs.data.tolist() # [-0.021698398515582085, 0.7752598524093628, -3.4673619270324707, -2.8005659580230713, 5.1081085205078125]
torch_probs = torch.tensor(probs)


softmax = torch.nn.Softmax(dim=0)
softmax_probs = softmax(torch_probs)
rounded_probs = torch.round(softmax_probs, decimals=2)


print(probs)