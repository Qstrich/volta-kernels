from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name="volta_ext", ext_modules=[CUDAExtension("volta_ext", ["triad.cu", "attn_fwd.cu", "attn_bwd.cu", "attn_kv.cu", "attn_kv2.cu"],
      extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]})], cmdclass={"build_ext": BuildExtension})
