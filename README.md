# TemporalSetInversion-OpenGL
An OpenGL implementation of [Temporal Set Inversion](https://github.com/cryvosh/TemporalSetInversion), demonstrating the Newton's cradle scene using GPU compute shaders.

## Prerequisites

- **Windows** (macOS and Linux are not supported due to compute shader limitations)
- CMake 3.10 or higher
- A GPU with OpenGL 4.3+ support
- vcpkg for dependency management
- Dependencies (via vcpkg):
  - GLFW3
  - GLM
  - ASSIMP
  - OpenGL

## Build and Run

### Windows
```powershell
mkdir build
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build . --config Debug
cd ..
.\build\Debug\tempinv.exe
```

## Benchmark Mode

Run performance benchmarks to compare FullVisit vs Incremental pass performance:

```powershell
.\build\Debug\tempinv.exe --benchmark [options]
```

**Benchmark Options:**
- `--benchmark`: Enable benchmark mode
- `--frames <n>`: Number of frames to benchmark (default: 300)
- `--warmup <n>`: Warmup frames before measurement (default: 30)
- `--dt <float>`: Physics timestep (default: 1.0/60.0)
- `--delta <float>`: Delta parameter (default: 0.01)
- `--epsilon <float>`: Epsilon parameter (default: 0.05)
- `--subdiv <int>`: Local subdivision level (default: 8)
- `--out <path>`: Output CSV path (default: benchmark.csv)

**Example:**
```powershell
.\build\Debug\tempinv.exe --benchmark --frames 500 --out results.csv
```

## Controls

- `W/A/S/D/Q/E`: move camera
- `Mouse`: look around
- `TAB`: toggle cursor capture
- `R`: hot-reload shaders
- `P`: pause/resume simulation
- `V`: toggle vsync
- `ESC`: quit

