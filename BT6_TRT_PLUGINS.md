# BT6 nets in lc0 through TensorRT plugins (branch `bt6-trt-plugins`)

This branch is lc0 master plus two small changes to the `onnx-trt` backend
(`src/neural/backends/onnx/network_onnx.cc`). With them lc0 runs Kovax's BT6 nets (1024x24x32h) through ONNX
Runtime's TensorRT provider, using a TensorRT plugin library for the BT6 attention and edge layers. On one RTX 5090
the BT6 7M INT8 net searches at about 11K evaluations per second from the start position.

The net is by Kovax, and several plugin kernels are derived from his lc0ex
(https://github.com/Kovax007/lczero-triton).

## What the branch adds

| Backend option | What it does |
|---|---|
| `trt_plugins='<lib>'` | Passes TensorRT plugin libraries to ONNX Runtime's TensorRT provider (`trt_extra_plugin_lib_paths`) and registers placeholder custom ops for nodes in the ONNX domain `trt.plugins`, so that ONNX Runtime accepts the graph. |
| `cuda_graph=N` | Optional, default 0 = off. On the N-th use of a batch size lc0 captures `Session::Run` as a CUDA graph and replays it afterwards. Outputs are bit-identical. |

Nothing changes for other nets or backends when the options are not given.

## What you need

1. **lc0 built from this branch** with the ONNX backend, against an ONNX Runtime build that has the TensorRT
   provider. We used the ONNX Runtime 1.24.2 GPU package with TensorRT 10.15.
2. **The plugin library**, the variant that registers its plugins when it is loaded, built against the TensorRT major
   version that ONNX Runtime uses.
3. **The net** as an lc0 ONNX network with plugin nodes.

Plugin libraries for Windows x64 and Linux x86_64 (TensorRT 10) and the BT6 7M INT8 net are in the release
[BT6 TensorRT plugins for lc0](https://github.com/lepned/lc0/releases/tag/bt6-trt-plugins-v1), together with a
README. Source and build scripts of the plugin library, and how the net file is made:
https://github.com/lepned/Ceres/tree/main/src/Ceres.Chess/NNEvaluators/Base/TensorRT/Plugins/bt6
(`BT6_ORT=1` builds the variant for lc0).

### Windows

meson options: `-Donnx=true -Donnx_libdir=<ORT>/runtimes/win-x64/native
-Donnx_include=<ORT>/buildTransitive/native/include`. Put ONNX Runtime's DLLs (`onnxruntime.dll`,
`onnxruntime_providers_shared.dll`, `_cuda.dll`, `_tensorrt.dll`) next to `lc0.exe`.

NVIDIA DLLs needed at run time, next to `lc0.exe` or on `PATH` (the same list as for upstream's `onnx-trt` package;
checked by removing them one at a time):

- CUDA 12: `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`, `cufft64_11.dll`
- cuDNN 9: `cudnn64_9.dll`, `cudnn_graph64_9.dll`. ONNX Runtime's providers import cuDNN, although this net does not
  use it.
- TensorRT 10: `nvinfer_10.dll`, `nvonnxparser_10.dll` and the builder resource DLL for the GPU. TensorRT 10.15 has one
  per architecture in its `bin` folder (`nvinfer_builder_resource_sm120_10.dll` for an RTX 5090; it is needed when an
  engine is built, not when a cached engine is loaded).

The Visual C++ 2015-2022 x64 runtime is needed as well.

Options can be put in an `lc0.config` file next to `lc0.exe`, but lc0 reads that file only when it runs as a UCI
engine: `backendbench` and `benchmark` need the options on the command line. A relative `--weights` path is resolved
against the working directory; a bare `trt_plugins` file name is found next to `lc0.exe`, and the engine cache
`trt_cache` is created there.

### Linux

Done on Ubuntu 20.04 without root.

- lc0 needs gcc 10 or newer (`CC=gcc-10 CXX=g++-10`).
- meson options: `-Donnx=true -Donnx_libdir=<ORT>/lib -Donnx_include=<ORT>/include` (from the NuGet package:
  `runtimes/linux-x64/native` and `buildTransitive/native/include`), `-Dcudnn_libdirs=<CUDA>/lib64
  -Dcudnn_include=<CUDA>/include` (lc0 finds libcudart and nvcc through these, also without cuDNN; without them
  `cuda_graph` is silently unavailable), `-Dnative_cuda=false`.
- Run-time libraries are found through `LD_LIBRARY_PATH`, not next to the binary: ONNX Runtime (`libonnxruntime.so`
  and its three provider libraries), TensorRT 10 (`libnvinfer.so.10`, `libnvonnxparser.so.10`,
  `libnvinfer_plugin.so.10` and the builder resource libraries), cuDNN 9 (ONNX Runtime's TensorRT provider needs it,
  although lc0 and this net do not use it) and CUDA 12 (cudart, cublas, cublasLt, cufft, curand). TensorRT and cuDNN
  can come from the wheels `tensorrt-cu12-libs==10.15.1.29` and `nvidia-cudnn-cu12`.
- One symlink is needed: `libonnxruntime.so.1 -> libonnxruntime.so`.
- The engine cache is `trt_cache/` next to the lc0 binary, so that folder must be writable.

## Run

```
lc0 --weights=BT6-7000000_trt_plugin_int8_lc0.pb.gz --backend=onnx-trt
    --backend-opts="trt_plugins='<dir>/bt6_trt_plugin_ort_trt10.dll',optimize=6"
```

On Linux the library is `libbt6_trt_plugin_ort_trt10.so`. The first start builds the TensorRT engine, which takes a few
minutes. Faster, with minibatch size 128: `--backend-opts="trt_plugins='...',optimize=6,cuda_graph=8,batch=128"`.

**If the engine build fails with `filterQDQFormats ... incorrectly marked as an int8 node`, use `optimize=5`.** This
happened on Linux with an A100 (TensorRT 10.15.1.29, also in TensorRT alone without lc0); the same TensorRT version
builds with `optimize=6` on Windows with an RTX 5090. On the A100 `optimize=5` costs no speed.

Why the two extra options help: TensorRT 10 spends about 0.8 ms of CPU time per batch enqueueing this net's 214
kernels, and replaying a CUDA graph removes that. lc0's default TensorRT profile is optimised for batch 256, while the
search sends about 120 positions per batch; `batch=128` builds the profile for 128.

## What has been tested

Two machines, both with ONNX Runtime 1.24.2 and TensorRT 10.15; BT6 7M INT8, evaluations per second from the start
position over 30 s:

| | Windows, RTX 5090, `optimize=6` | Linux (Ubuntu 20.04), one A100, `optimize=5` |
|---|---|---|
| plain | 11.0K | 4.1K |
| with `cuda_graph=8,batch=128` | 11.4K | 4.1K |

- Windows: a fresh clone of lc0 master with these changes, built as above, runs the release's net and library.
- Linux: lc0 built from this branch runs the release's net and Linux library, including a fresh engine build. The A100
  is the limit there: TensorRT alone gives 4.2K positions per second at batch 128 for this net.
- Puzzles (rating group 2700, 4000 puzzles, BT6 5.4M INT8 with `cuda_graph=8,batch=128`, Windows): policy 2806, top-3
  3323, value 2931, the same within noise as without the options.

Not tested: other GPUs than these two, several GPUs, tournament games with `cuda_graph`, `optimize=6` on other Linux
machines. `cuda_graph` is not supported with `steps` > 1.

The release's libraries are built with CUDA 12.9 (they need a CUDA 12 capable driver; the Linux one was run on a driver
for CUDA 12.7) and contain code for sm_80, 86, 89, 90, 100, 103, 120 and 121, plus PTX that the driver compiles for any
other architecture from sm_80 up. The Linux library needs glibc 2.17 or newer and `libnvinfer.so.10` on the library path.
