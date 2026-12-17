# BuildingDetector Studio

Сегментация зданий на аэрофотоснимках: C++20, LibTorch, OpenCV, Qt 6 / QML.

## 1. Подготовка (Windows, Git Bash)

Зависимости: MSVC x64, CMake, OpenCV 4, LibTorch, Qt 6.8+ (GUI). Для GPU — CUDA-версия LibTorch и совместимый CUDA Toolkit. Команды рассчитаны на настроенные локальные профили `local-cpu` и `local-cuda` в `CMakeUserPresets.json` (не хранится в Git).

Из корня проекта:

```bash
export PATH="/c/Qt/6.12.0/msvc2022_64/bin:/c/libs/opencv/build/x64/vc16/bin:$PATH"
cmake --list-presets
```

Для инференса помести выбранные веса в `models/bds_unet_v1.pt`. Датасет WHU для обучения и тестов: `data/whu/raw/{train,val,test}/{image,label}/`.

## 2. Обнаружение зданий (GPU)

```bash
cmake --preset local-cuda
cmake --build --preset local-cuda --target bds_predict
./build/cuda/Release/bds_predict.exe "models/bds_unet_v1.pt" "data/whu/raw/val/image/val_3.tif" cuda
```

## 3. Обнаружение зданий (CPU)

```bash
cmake --preset local-cpu
cmake --build --preset local-cpu --target bds_predict
./build/qt/Release/bds_predict.exe "models/bds_unet_v1.pt" "data/whu/raw/val/image/val_3.tif" cpu
```

Можно заменить путь к изображению на свой PNG, JPG или TIFF. Например, `inputs/photo.png`. Если режим не указан, используется CPU.

Результаты (перезаписываются при новом запуске):

## 4. Запуск GUI (CPU)

```bash
cmake --preset local-cpu
cmake --build --preset local-cpu --target BuildingDetectorStudio
./build/qt/Release/BuildingDetectorStudio.exe
```

Пока GUI — просмотрщик изображений; интеграция анализа ещё не завершена.

## 5. Обучение U-Net (CUDA)

Актуальный Trainer использует подготовленный набор `data/prepared/{train,val,test}/{image,label}` и `manifest.csv`, `COMPLETE`. C++20, batch 8, Adam, 40 эпох, BCE + soft Dice, BatchNorm и аугментации. Текущий CLI требует CUDA. Не перезаписывать эксперимент и не менять базовые настройки при resume.

```bash
cmake --preset local-cuda -DBDS_BUILD_TRAINER=ON
cmake --build --preset local-cuda --target bds_train
./build/cuda/Release/bds_train.exe --output outputs/new_experiment
# Для возобновления ранее начатого эксперимента:
./build/cuda/Release/bds_train.exe --resume --adaptive --output outputs/mixed_v3_dice
```

Веса для inference: `outputs/mixed_v3_dice/unet_best.pt`, architecture `bn`. Полный checkpoint нужен только для восстановления обучения. См. [10.3D](docs/TRAINING_10_3D.md). Для оценки качества и актуального статуса см. [10.3H](docs/EVALUATION_10_3H.md) и [PROGRESS](docs/PROGRESS.md). На момент документационного коммита evaluator предоставлен отдельно в чате, требуется применить исходники и пройти локальные тесты.

## 6. Smoke-тесты

```bash
cmake --preset local-cuda -DBDS_BUILD_TESTS=ON
cmake --build --preset local-cuda --target dataset_smoke
./build/cuda/Release/dataset_smoke.exe data/whu/raw/val/image/val_3.tif data/whu/raw/val/label/val_3.tif

cmake --build --preset local-cuda --target unet_train_smoke
./build/cuda/Release/unet_train_smoke.exe

cmake --build --preset local-cuda --target geometry_smoke
./build/cuda/Release/geometry_smoke.exe
```

Тест геометрии использует `val_3.tif` и записывает результаты в `outputs/geometry/`. Для CPU замени профиль на `local-cpu`, а `build/cuda` на `build/qt`.

## 7. Сборка всего проекта / сброс кеша

```bash
cmake --preset local-cpu
cmake --build --preset local-cpu
```

При проблемах с кешем:

```bash
cmake --preset local-cuda --fresh
cmake --build --preset local-cuda --target bds_predict
```