# BuildingDetector Studio

Сегментация зданий на аэрофотоснимках. C++20, LibTorch, OpenCV, Qt 6 / QML.

## 1. Подготовка (Windows, Git Bash)

Необходимы MSVC x64, CMake, OpenCV 4, Qt 6.8+ и LibTorch. Для GPU — CUDA-версия LibTorch и совместимый CUDA Toolkit. Локальные профили `local-cpu` и `local-cuda` задаются в `CMakeUserPresets.json` (не хранится в Git).

```bash
cd /d/progect/BuildingDetectorStudio
export PATH="/c/Qt/6.12.0/msvc2022_64/bin:/c/libs/opencv/build/x64/vc16/bin:$PATH"
cmake --list-presets
```

## 2. Запуск GUI (CPU)

```bash
cmake --preset local-cpu
cmake --build --preset local-cpu --target BuildingDetectorStudio
./build/qt/Release/BuildingDetectorStudio.exe
```

## 3. Обучение U-Net (GPU)

```bash
cmake --preset local-cuda
cmake --build --preset local-cuda --target bds_train
./build/cuda/Release/bds_train.exe
```

## 4. Обучение U-Net (CPU)

```bash
cmake --preset local-cpu
cmake --build --preset local-cpu --target bds_train
./build/qt/Release/bds_train.exe
```

Параметры обучения меняются в `study/LibTorchBasics/train.cpp`: `batch_size`, `num_epochs`, `learning_rate`, `output_dir`. После изменения пересобрать `bds_train`. Каждый запуск обучает модель с нуля; для нового эксперимента указать новый `output_dir`.

Датасет WHU: `data/whu/raw/{train,val,test}/{image,label}/`.

## 5. Проверка U-Net на GPU

```bash
cmake --preset local-cuda
cmake --build --preset local-cuda --target unet_train_smoke
./build/cuda/Release/unet_train_smoke.exe
```

Мониторинг GPU в отдельном терминале:

```bash
nvidia-smi -l 1
```

## 6. Проверка загрузки изображения и маски

```bash
cmake --preset local-cuda
cmake --build --preset local-cuda --target dataset_smoke
./build/cuda/Release/dataset_smoke.exe data/whu/raw/test/image/0.tif data/whu/raw/test/label/0.tif
```

При необходимости заменить `0.tif` именем существующей пары.

## 7. Результаты обучения

```bash
ls -lh outputs/mini/
cat outputs/mini/metrics.csv
```

Заменить `mini` на имя нужного эксперимента. `unet_best.pt` — лучшая модель по Validation Dice, `unet_last.pt` — последняя модель, `metrics.csv` — история обучения.

## 8. Чистая конфигурация при проблемах с CMake

```bash
cmake --preset local-cuda --fresh
cmake --build --preset local-cuda --target bds_train
```

Для CPU заменить `local-cuda` на `local-cpu`. Все команды запускаются из корня проекта.
