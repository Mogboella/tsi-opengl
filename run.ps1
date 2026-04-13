# run.ps1
$ErrorActionPreference = "Stop"

if (Test-Path build) { Remove-Item build -Recurse -Force }

cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/Users/Nkem/vcpkg/scripts/buildsystems/vcpkg.cmake

cd build
cmake --build . --config Debug
cd ..

.\build\Debug\tempinv.exe