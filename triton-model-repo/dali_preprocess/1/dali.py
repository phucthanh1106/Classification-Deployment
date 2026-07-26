import nvidia.dali.fn as fn # The standard convention used to import DALI’s Functional API.
import nvidia.dali.types as types
from nvidia.dali.pipeline import pipeline_def
import nvidia.dali.plugin.triton as triton
import nvidia.dali as dali
from nvidia.dali.plugin.triton import autoserialize
import numpy as np

@autoserialize
@pipeline_def(batch_size=1, num_threads=2, device_id=0)
def pipeline():
    images = fn.external_source(
        name="INPUT_0", device="cpu", dtype=types.UINT8, ndim=3, layout="HWC"
    )

    # Extract the shape of the image
    orig_shape = images.shape()[0:2]
    orig_shape_fp32 = fn.cast(orig_shape, dtype=types.FLOAT)

    # Transfer the image tensor data from cpu to gpu
    images = images.gpu()

    images = fn.color_space_conversion(
        images, image_type=types.BGR, output_type=types.RGB,
    )

    # Resize to 224x224
    # roi are regions of intersts which tells Dali which part of the image it should look at
    images = fn.resize(
        images,
        roi_start=types.Constant([0.0, 0.0], dtype=types.FLOAT),
        roi_end=fn.cast(orig_shape_fp32, dtype=types.FLOAT),
        resize_x=224,      
        resize_y=224,
        interp_type=types.INTERP_LINEAR,  # Matches PyTorch's default Bilinear interpolation
        antialias=False                   # Matches standard torchvision behavior
    )   

    # images = fn.reshape(images, layout="HWC")

    # Normalize using ImageNet statistics (crop_mirror_normalize handles the /255.0)
    images = fn.crop_mirror_normalize(
        images,
        dtype=types.FLOAT16,
        output_layout="CHW",
        mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
        std=[0.229 * 255, 0.224 * 255, 0.225 * 255],
    )

    images = fn.expand_dims(images, axes=[0])

    return images