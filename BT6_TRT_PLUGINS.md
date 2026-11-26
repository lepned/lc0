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
   provider. We used the ONNX Runtime 1.24.2 GPU package with TensorRT 10.15 and meson options
   `-Donnx=true -Donnx_libdir=<ORT>/runtimes/win-x64/native -Donnx_include=<ORT>/buildTransitive/native/include`.
   Put ONNX Runtime's DLLs (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `_cuda.dll`, `_tensorrt.dll`) next
   to `lc0.exe` and the TensorRT 10 DLLs on `PATH`.
2. **The plugin library**, the variant that registers its plugins when it is loaded, built against the TensorRT major
   version that ONNX Runtime uses.
3. **The net** as an lc0 ONNX network with plugin nodes.

A Windows x64 plugin library (TensorRT 10) and the BT6 7M INT8 net are in the release
[BT6 TensorRT plugins for lc0](https://github.com/lepned/lc0/releases/tag/bt6-trt-plugins-v1), together with a
README. Source and build scripts of the plugin library (Windows and Linux), and how the net file is made:
https://github.com/lepned/Ceres/tree/main/src/Ceres.Chess/NNEvaluators/Base/TensorRT/Plugins/bt6
(`BT6_ORT=1` builds the variant for lc0).

## Run

```
lc0 --weights=BT6-7000000_trt_plugin_int8_lc0.pb.gz --backend=onnx-trt
    --backend-opts="trt_plugins='<dir>/bt6_trt_plugin_ort_trt10.dll',optimize=6"
```

The first start builds the TensorRT engine, which takes a few minutes. Faster, with minibatch size 128:
`--backend-opts="trt_plugins='...',optimize=6,cuda_graph=8,batch=128"`.

Why the two extra options help: TensorRT 10 spends about 0.8 ms of CPU time per batch enqueueing this net's 214
kernels, and replaying a CUDA graph removes that. lc0's default TensorRT profile is optimised for batch 256, while the
search sends about 120 positions per batch; `batch=128` builds the profile for 128.

## What has been tested

One machine: Windows, RTX 5090, ONNX Runtime 1.24.2, TensorRT 10.15.

| | Evaluations per second (start position, 30 s) |
|---|---|
| BT6 7M INT8 | 11.0K |
| BT6 7M INT8 with `cuda_graph=8,batch=128` | 11.4K |

- A fresh clone of lc0 master with these changes, built as above, runs the release's net and library.
- Puzzles (rating group 2700, 4000 puzzles, BT6 5.4M INT8 with `cuda_graph=8,batch=128`): policy 2806, top-3 3323,
  value 2931, the same within noise as without the options.

Not tested: Linux (the plugin library builds and runs on Linux with TensorRT 10, but lc0 with it has not been
built or run there), GPUs other than the RTX 5090, several GPUs, tournament games with `cuda_graph`. `cuda_graph` is
not supported with `steps` > 1.

The release's Windows library is built with CUDA 12.9 (it needs a driver that supports CUDA 12.9) and contains code for
sm_80, 86, 89, 90, 100, 103, 120 and 121, plus PTX that the driver compiles for any other architecture from sm_80 up.
