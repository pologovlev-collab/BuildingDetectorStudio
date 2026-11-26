# 1. Переходим в корень проекта
cd /d/progect/BuildingDetectorStudio

# 2. Компилируем C++ и обновляем QML
cmake --build build/qt --config Release

# 3. Сообщаем Windows, где находятся библиотеки Qt
export PATH="/c/Qt/6.12.0/msvc2022_64/bin:$PATH"

# 4. Запускаем программу
./build/qt/Release/SampleApp.exe

cmake --build build/torch-basics --config Release

./build/torch-basics/Release/unet_train_smoke.exe

cmake -S study/LibTorchBasics \
  -B build/torch-basics \
  -G "Visual Studio 18 2026" \
  -A x64 \
  -DTorch_DIR="C:/libs/libtorch/share/cmake/Torch" \
  -DOpenCV_DIR="C:/libs/opencv/build"