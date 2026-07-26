import tritonclient.grpc as grpcclient
import numpy as np
import cv2
import torch

# 1. Read the image locally. Keep it as raw UINT8 pixels! and it stays as NUMPY ARRAY
img = cv2.imread("/home/fil/thanhpt/classification-deployment/pt-to-engine/data/bien-xanh.jpg")

# # Triton expects a batch size dimension, so we make it [1, H, W, 3]
# # img = np.expand_dims(img, axis=0)
# green_img = np.zeros((224, 224, 3), dtype=np.uint8)

# # 2. Assign 255 to the second channel (Index 1 is Green in both RGB and BGR)
# green_img[:, :, 1] = 255

# Initialize gRPC client (Port 8001)
client = grpcclient.InferenceServerClient(url="localhost:8030")

# 2. Match your ensemble input contract exactly: UINT8 and [1, H, W, 3]
infer_input = grpcclient.InferInput("input_image", img.shape, "UINT8")

# Packages it directly into Triton's optimized memory buffer
infer_input.set_data_from_numpy(img)

# 3. Request your master ensemble output name
infer_output = grpcclient.InferRequestedOutput("results" )

print("Sending inference request for PLATES...")
response = client.infer(
    model_name="ensemble",  # FIXED: Target the ensemble folder name
    inputs=[infer_input],
    outputs=[infer_output]
)

# 4. Extract the results using the ensemble's public output name
results = response.as_numpy("results")

for result in results:
    torch_probs = torch.tensor(result)
    rounded_probs = torch.round(torch_probs, decimals=2)

    print(torch_probs)


