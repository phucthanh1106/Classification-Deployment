import json
import cv2
import numpy as np
from ultralytics.utils.nms import non_max_suppression
import torch
try:
    import triton_python_backend_utils as pb_utils
except ModuleNotFoundError:
    pb_utils = None


class TritonPythonModel:
    def initialize(self, args):
        """
        Executed ONCE when Triton loads the model.
        """
        self.model_config = json.loads(args['model_config'])
        
        output0_config = pb_utils.get_output_config_by_name(self.model_config, "OUTPUT_0")
        self.output0_dtype = pb_utils.triton_string_to_numpy(output0_config['data_type'])

    def execute(self, requests):
        """
        Executed every time the ensemble scheduler passes engine outputs here.
        """
        responses = []
        
        for request in requests:
            # 1. Grab the raw engine predictions tensor [Batch, 5]
            in_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT_0")

            # Turn into numpy to be able to do math
            output_data = in_tensor.as_numpy() 

            # Convert to PyTorch tensor 
            # torch_outputs = torch.from_numpy(output_data)

            shifted = output_data - np.max(output_data, axis=1, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / np.sum(exp, axis=1, keepdims=True )

            # Make the output tensor a numpy array with fp32
            output_tensor = probs.astype(np.float16)
            
            # Make this tensor a highly optimized C++ structural container for Triton
            output_tensor = pb_utils.Tensor("OUTPUT_0", output_tensor.astype(self.output0_dtype))

            # Send the response
            inference_response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
            # inference_response = pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("class id", cls_id)])

            responses.append(inference_response)
            
        return responses

    def finalize(self):
        """
        Executed ONCE when Triton shuts down.
        """
        print('Cleaning up and shutting down Python backend postprocess model.')