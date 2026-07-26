import tritonclient.grpc as grpcclient
client = grpcclient.InferenceServerClient(url="localhost:8030")
metadata = client.get_model_metadata("ensemble")
print(metadata)