
import torch, torchcodec
import nvdiffrast.torch as dr
import cupid, motif
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
print("torchcodec", torchcodec.__version__)
ctx = dr.RasterizeCudaContext(device="cuda:0")
print("nvdiffrast compilato e funzionante")
from torchcodec.decoders import VideoDecoder
print("torchcodec carica FFmpeg correttamente")
