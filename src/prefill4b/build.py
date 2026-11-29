"""JIT build of the prefill4b extension (torch.utils.cpp_extension, into TORCH_EXTENSIONS_DIR on scratch)."""
import os
_EXT = None

def ext(verbose=False):
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
        srcs = [os.path.join(here, f) for f in ("bindings.cpp", "gemm_w4.cu") if os.path.exists(os.path.join(here, f))]
        if os.path.exists(os.path.join(here, "glue.cu")):
            srcs.append(os.path.join(here, "glue.cu"))
        flags = os.environ.get("P4_FLAGS", "").split()
        # target GPU: prod.env.configure() exports the detected one (same rule as the decode megakernel)
        arch = os.environ.get("COBALTKERNEL_NVCC_ARCH", "-gencode arch=compute_120a,code=sm_120a").split()
        name = "prefill4b_ext" + ("_" + "_".join(f.strip("-D").replace("=", "") for f in flags) if flags else "")
        _EXT = load(name=name, sources=srcs, extra_cflags=["-O3"],
                    extra_cuda_cflags=["-O3", "-lineinfo", *arch, *flags],
                    verbose=verbose)
    return _EXT
