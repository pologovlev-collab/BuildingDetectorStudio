# 10.3H — оценка качества и переход к GUI

Статус на 17.12.2026: на исходном HEAD d1f47d2 evaluate.cpp пуст; исправленные файлы и evaluator предоставлены автору в архиве BDS_10_3H_update.zip в чате. Этот документ не утверждает, что код архива уже в Git. Перед заменой файлов проверить чистоту дерева и diff. Trainer, U-Net и веса не меняются.

## Актуальный компактный вариант (решение автора 17.12.2026)

Архив не применять. Вручную исправить FP/FN, ссылки const cv::Mat&, include OpenCV, проверки масок/вероятностей, LUT фильтрацию, default config и stoi. Один профиль за запуск, prepared image/label, sourceName как в train.cpp, сортировка перед shuffle с seed 42, лимит на источник (0 = все). Один forward на изображение для всех порогов и способов обработки. Validation: 0.30..0.70 шаг 0.05, raw/clean (при желании components); test: только один фиксированный порог и режим, без подбора. CSV в stdout, прогресс/ошибки в stderr. CLI целевой: bds_evaluate val 128 baseline; bds_evaluate test 0 baseline 0.45 raw. Веса и data/prepared можно зафиксировать внутри программы для текущего эксперимента. Метрики micro по источникам и ALL. Подготовленные тайлы 256x256 не позволяют измерить эффект overlap/weighted на масштабе 1; не делать такой вывод, целые сцены — отдельный эксперимент с контролем leakage. Сценарий из архива ниже оставлен только как историческая расширенная альтернатива, его команды не подходят компактной версии. GUI: src/gui/Main.qml, AnalysisController.h/.cpp, при необходимости main.cpp; обновить CMake/QML resource alias, оставить ExampleUi/Main. Без переписывания U-Net и Trainer.

## Историческая расширенная реализация — не применять без отдельного решения

### Исправления архива

- Metrics: FP = countNonZero(prediction)-TP; FN = countNonZero(target)-TP; исправлена перестановка FP/FN. Новый calculateMaskMetrics принимает const cv::Mat& и использует общий validMask. Tensor calculateMetrics для Trainer сохранён по смыслу.
- MaskPostprocessor: проверка бинарности через inRange(1,254), проверка перед raw, проверка minComponentPixels и диапазонов параметров, NaN/Inf в probability map. Connected components: keep[label] = 0/255, затем один проход по labels.ptr<int>(y) с записью в result.ptr<unsigned char>(y). Восстановление O(N+K), вместо O(K+MN) для M прошедших фильтр компонент.
- Predictor: default config в публичном методе; TTA/overlap/multiscale не переписывались.
- BuildingAnalyzer: rebuildAnalysis(image, probabilities, config) позволяет пересчитать mask/overlay/objects без повторного U-Net; при смене картинки/весов/inference cache инвалидируется. Матрица probabilities разделяет буфер cv::Mat, считать её read-only.
- CLI: строгий разбор stride и threshold, поддержка компонентных режимов. CMake: evaluation_smoke.

## Сборка и эксперимент (после применения архива)

```bash
cmake --preset local-cuda -DBDS_BUILD_TESTS=ON
cmake --build --preset local-cuda --target evaluation_smoke bds_evaluate bds_predict
./build/cuda/Release/evaluation_smoke.exe
W=outputs/mixed_v3_dice/unet_best.pt
D=data/prepared
E=./build/cuda/Release/bds_evaluate.exe
$E "$W" "$D" val 8 sweep sweep both outputs/evaluation/smoke_val.csv cuda bn tiles
$E "$W" "$D" val 128 sweep sweep sweep outputs/evaluation/val_tiles.csv cuda bn tiles
$E "$W" "$D" val 128 sweep sweep sweep outputs/evaluation/val_whu_scenes.csv cuda bn whu-scenes
```

Профили baseline(256/uniform), overlap(128/uniform), weighted(128/weighted), multiscale(0.5,1,1.5), tta(4 flips including identity), maximum(multiscale+tta). Threshold sweep=0.30..0.70 шаг 0.05. Morphology raw/clean(3x3 open+close)/components(min20)/clean-components, both = raw+clean. Для 256x256 baseline/overlap/weighted при scale 1.0 эквивалентны с погрешностью float; overlap оценивать по целым WHU-сценам. Режим whu-scenes восстанавливает только полные группы 4 тайлов одного original и координат (0,0),(256,0),(0,256),(256,256). Это отфильтрованная подвыборка, не весь датасет. v4 manifest содержит только сохранённые размеченные пары; отсутствующие файлы — ошибка. Фиксированный seed=42, лимит на источник; samples.csv сохраняет использованный список.

Сначала выбираем по validation, фиксируем один профиль, threshold, morphology (и веса). Пример, не реальный результат подбора:

```bash
$E "$W" "$D" test 0 weighted 0.45 clean outputs/evaluation/test_tiles.csv cuda bn tiles
$E "$W" "$D" test 0 weighted 0.45 clean outputs/evaluation/test_whu_scenes.csv cuda bn whu-scenes
```

Test запрещает sweep/both. 0 = все; ограниченный test требует явно указать размер выборки. Отдельные отчёты tiles и scenes. CSV: profile, split, source, unit, images, threshold, morphology, tp/fp/fn, precision/recall/dice/iou, inference_seconds, postprocess_seconds, mean_inference_ms. Метрики micro по пикселям; undefined = NaN. Время инференса без загрузки, метрик и постпроцессинга; один первичный warmup исключён; время повторено в строках разных threshold, его нельзя суммировать по всем строкам. Для строгого эксперимента записать версию весов, git SHA, набор файлов, устройство.

## Проверки и остаточные риски

В среде наставника прошли изолированный C++20 harness парсинга и выборки manifest, 64 сравнения LUT со старым алгоритмом и 100 тестов TP/FP/FN на Python/OpenCV. **Не выполнены** полный native C++ build Windows/CUDA, evaluation_smoke.exe и реальные val/test; их логи требуются для закрытия 10.3H. Не публиковать фиктивные значения метрик. Не менять модель по test.

## 11: минимальная GUI-архитектура

1. AnalysisController (QObject, Q_PROPERTY busy/status/error/image/result, Q_INVOKABLE load/analyze/select/export), регистрация до загрузки QML.
2. Запуск Predictor/BuildingAnalyzer в отдельном потоке QtConcurrent/QFutureWatcher; один активный анализ, копия входной конфигурации, передача результата GUI-потоку, проверка идентификатора изображения/запроса, корректное завершение приложения. CMake Qt6::Concurrent.
3. Оригинал/mask/overlay и единая координатная система zoom/pan. Для MVP — уникальные временные файлы QUrl; в дальнейшем QQuickImageProvider. Контуры выделения отдельным слоем; не закрашивать маску при NLP.
4. Threshold/morphology/minArea через rebuildAnalysis, без нового forward. Смена inference/изображения/модели инвалидирует кеш.
5. Выбор объекта pointPolygonTest в пиксельных координатах, свойства из BuildingCandidate, экспорт JSON/PNG.
6. Позже — детерминированный CommandExecutor и классификатор intent + параметры; поддерживаем только реально имеющиеся признаки. XGBoost при запасе времени. Не реализовывать GUI обучения/датасета и сложное редактирование полигонов до MVP.
