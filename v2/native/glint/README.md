# White-glint CPU backend

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

`direct_white.cpp` provides the rectangular glint-first detector as
`aim_direct_white`, separate from the frozen ellipse/YOLO-gated detector below.
It moves thresholding, connected components, weighted central moments, shape
gates, stable mass ordering and ambiguity checks into one C++ call. Contexts
reuse OpenCV scratch arrays and moment/candidate vector capacity. Inputs remain
read-only; Python retains only configuration, tracking state and owned metadata.

Opt in on the parallel entry with both
`--direct-white-native --direct-component-library /absolute/path/libaim_direct_white.so`.
The existing `--front-library` is still required for NV21 white conversion.
Warmup and formal tracking share the selected component backend. An absent,
old or incompatible component library raises an error; there is no silent
fallback. The component context closes on success and failure. Old commands
and installed Apps retain their previous backend. Scheduling, observation
timestamps, thresholds and AIMO output semantics do not change.

Build target `aim_direct_white` uses the same OpenCV core/imgproc installation.
The standalone ARM build is:

```sh
g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off \
    -I/usr/include/opencv4 direct_white.cpp \
    -lopencv_imgproc -lopencv_core -o libaim_direct_white.so
```

`test_direct_components.py` takes `AIM_DIRECT_COMPONENT_LIBRARY` explicitly;
`benchmark_direct_components.py` runs a saved-NV21 ABBA comparison. Discrete
decisions must match exactly; numerical metadata uses absolute tolerance 1e-9
and relative tolerance 1e-10 for native/LAPACK summation differences. It does
not run a camera, NPU or motor. Reference and native OpenCV versions are saved
alongside the measurements.

The additive `aim_nv21_white_crop` operation in `nv21_front.cpp` produces
`min(B,G,R)` directly from NV21, with the same integer BT.601 rounding/clipping
as `aim_nv21_bgr_crop`. It is not a luma or grayscale approximation. Opt in with
`--direct-white-native` in `parallel_glint_pipeline.py`; the old conversion
remains the default. Both ordinary and warmup trackers use the chosen path.
An old ABI-1 library still works in default mode; explicit white mode requires
the new symbol and fails clearly if it is absent. No borrowed input address is
retained. Tests are in `test_direct_white_native.py`, with an explicit
`AIM_NV21_FRONT_LIBRARY` path; `benchmark_direct_white_native.py` performs a
saved-image PC ABBA replay without hardware access.

`white_glint.cpp` implements the frozen `v2/tools/white_glint.py` detector in a
single C++17 call. It keeps the ellipse support, encoded intensity thresholds,
connected-component gates, weighted centroid, covariance, component competition
and invalid-result reasons. It does not implement a ball-center calibration.

Build with CMake and an OpenCV 4 installation containing `core` and `imgproc`:

```text
cmake -S v2/native/glint -B build/glint -DOpenCV_DIR=<opencv-cmake-directory>
cmake --build build/glint --config Release --parallel 2
```

On CAM2 with system development headers/libraries, a direct build also works:

```sh
g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off \
    -I/usr/include/opencv4 white_glint.cpp \
    -lopencv_imgproc -lopencv_core -o libaim_white_glint.so
```

The Python bridge is explicit and retains the legacy result dictionary:

```python
from white_glint import GlintConfig
from white_glint_native import NativeWhiteGlint

with NativeWhiteGlint('/absolute/path/libaim_white_glint.so') as detector:
    result = detector(bgr_uint8, {'box': [x0, y0, x1, y1]}, config)
```

Pass the frozen configuration used by the application. The existing Python
defaults and application deployment are not changed by loading this module.
Windows callers must supply OpenCV/CUDA DLL directories through `dll_dirs` if
those dependencies are outside the loader search path. ABI/load failures raise;
there is no silent switch to a different detector.

Input memory is borrowed read-only for the duration of a call. The bridge copies
unsupported NumPy strides. Each native context reuses scratch buffers; C result
memory expires on that context's next call. The Python bridge serializes each
context and copies metadata before releasing its lock. Independent callers may
create independent contexts. Call `close()` or use a context manager.

The bridge marshals validated array addresses while local references retain the
arrays through the synchronous native call. This avoids the temporary cyclic
objects created by NumPy/ctypes `data_as` casts. `address_arguments=False` retains
the old marshalling for explicit regression measurements; it does not select a
different native algorithm or change the C ABI.

The backend uses one OpenCV worker thread. No fast-math flag is used. It fuses
per-component scans into shared moment passes rather than repeatedly allocating
NumPy masks for every reflection fragment.

Regression and measurements:

- `test_white_glint_native.py`: explicit library through `AIM_GLINT_LIBRARY`.
- `benchmark_glint_native.py`: hashed real ROIs, all six configurations for
  agreement, ABBA timing using the frozen selected configuration.
- `benchmark_glint_pipeline.py`: saved cropped frames, actual same-frame NPU
  proposals, serial Python / serial C++ / fixed dual-core C++ comparison.
- `benchmark_glint_buffers.py`: paired marshalling/input-reuse/head-copy and
  GC timing comparisons. The split-process pipeline now defaults to one owned
  reusable RGB/SDK input; borrowed SDK heads remain an explicit experiment.

The split-process replay now uses `SharedStageMailbox`: two fixed slots with
per-slot ownership semaphores, sequence/generation checks, and a fixed metadata
packet. Pixels and NPU heads remain in shared arrays until the consumer releases
the lease. Explicit `transport='queue'` retains the original regression path.
The algorithm and desktop App default entry are separate from this replay path.

See the dated report in `v2/docs` for timing scopes and measured limitations.
