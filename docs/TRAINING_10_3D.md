# 10.3D — фактический Trainer: руководство для разбора и защиты

Основание: `src/ml/Trainer.h`, `src/ml/Trainer.cpp`, `src/cli/train.cpp` на коммите `d1f47d2`. Это описание уже существующей реализации, а не новый код. Не менять обученные веса или конфигурацию checkpoint ради изучения. Финальный 40-epoch результат ещё нужно подтвердить реальным CSV.

## 1. Входные параметры и запуск

`TrainConfig` хранит batch_size, num_epochs, learning_rate, seed, output_dir, use_batch_norm, augmentation, require_cuda, resume, adaptive_lr, checkpoint_every_batches, stop_after_batches, dataset_id. Значения по умолчанию в заголовке (batch 4, epochs 4) переопределяются CLI: batch 8, epochs 40, lr 0.001, BN и augmentation включены, CUDA обязательна. CLI default output — outputs/mixed_v3; фактический эксперимент автора — outputs/mixed_v3_dice. Путь задаётся --output. --smoke ограничивает данные до 32 на источник (5 train, 4 val), 2 эпохи по умолчанию и checkpoint каждые 10 batches. --stop-after N разрешён только в smoke для проверки возобновления. --epochs задаёт общий предел завершённых эпох, не дополнительные эпохи. --batch-size нельзя произвольно менять при resume.

```bash
./build/cuda/Release/bds_train.exe --resume --adaptive --output outputs/mixed_v3_dice
```

Команда для возобновления, не для повторного обучения после достижения 40 эпох.

## 2. Загрузка и аудит данных (train.cpp)

- collectReady: перечисляет PNG в image, ищет label с тем же именем, создаёт TileSample с x=y=0 (уже нарезанные тайлы), сортирует пути. Старый collectSamples рассчитан на нарезку исходников 512x512 и здесь не нужен.
- sourceName: отрезает последний суффикс _NNNNNNN, сохраняя подчёркивания в названии источника. reportSources считает размеры групп.
- csvFields: разбирает кавычки/удвоенные кавычки, разделяет только запятые вне кавычек, удаляет CR.
- verifyInventory: проверяет заголовок manifest, split, уникальность RGB-хешей, допустимый building_pixels, имена и состав train/val; требует положительные пиксели каждого ожидаемого источника. Не перепроверяет содержимое PNG по SHA256 и не гарантирует отсутствие near duplicates.
- smokeSubset: std::mt19937(42), раздельные группы по источникам, если в выбранной группе нет положительной маски, подставляет одну при наличии. Это smoke, не репрезентативная оценка.
- datasetId: FNV-1a 64-bit по байтам manifest и отсортированным путям, префикс smoke/full. Это идентификатор совместимости данных/списков, не криптографический хеш фактических PNG.
- main: проверяет COMPLETE, CUDA, загружает train/val, аудит, при необходимости smoke, вычисляет dataset_id, вызывает trainModel. Test в тренировку не входит.

## 3. Batch, тензоры и обучение

loadBatch получает полуинтервал [start,end), загружает парные image/mask, при обучении применяет согласованные аугментации с RNG, проверяет формы [3,256,256] и [1,256,256], stack добавляет batch-ось, to(device) переносит обе матрицы на GPU. Последний батч может быть неполным. Изображение RGB float 0..1, маска float 0/1.

При каждой итерации adam.zero_grad очищает накопленные градиенты; forward возвращает logits [B,1,256,256]; loss.backward запускает autograd по графу; adam.step обновляет зарегистрированные параметры. loss.item<double>() извлекает число (синхронизация GPU), проверка isfinite прерывает работу при NaN/Inf. State.loss_sum += loss * число примеров и State.next = end; это позволяет продолжить неполную эпоху без повторного подсчёта её завершённых батчей.

Adam поддерживает моменты градиента m_t=β1*m_(t-1)+(1-β1)*g_t и v_t=β2*v_(t-1)+(1-β2)*g_t^2; поправка смещения, затем θ -= lr*m_hat/(sqrt(v_hat)+eps). Обычно AdamOptions использует betas 0.9/0.999 и eps 1e-8 по умолчанию; здесь явно задаётся lr. Для resume нужны не только параметры θ, но и моменты, шаги и настройки оптимизатора.

## 4. BCEWithLogits + soft Dice

BCEWithLogits принимает logits без предварительного sigmoid; численно устойчивый эквивалент -[y log p+(1-y) log(1-p)] с p=sigmoid(z). Функция использует среднее по элементам. Soft Dice = (2*sum(p*y)+1)/(sum(p)+sum(y)+1), суммы по всему батчу, smooth=1. Итог loss=0.5*BCE+0.5*(1-softDice). Soft Dice дифференцируем по вероятностям; hard Dice по threshold для обучения не подходит. BCE учитывает ошибки отдельных пикселей, Dice способствует перекрытию и помогает при дисбалансе классов. Это batch-wise loss; итоговый val Dice считается иначе — по накопленным целым TP/FP/FN.

## 5. Состояние обучения и сохранение

State.epoch = число завершённых эпох (0 до старта), next = индекс следующего тайла внутри текущей перестановки, best_epoch и best_dice = лучший validation Dice, loss_sum = взвешенная сумма loss текущей эпохи, adaptive_from = граница активации adaptive LR (-1 выключен), history = CSV завершённых эпох.

signature: версия формата/формула loss, dataset_id, размеры train/val, tile size, batch, seed, базовый lr, BN и все вероятности augmentation. Проверка при загрузке не даёт случайно продолжить несовместимый эксперимент. num_epochs намеренно не входит (можно увеличить предел); output_dir не входит; adaptive_lr управляется состоянием. Смена данных при неизменных manifest/путях не обнаружится.

saveCheckpoint: OutputArchive root, вложенные m/o для model и optimizer (общий compilation unit); сохраняет state, history, signature, потоковое представление mt19937 и состояние CPU Torch RNG. Имя checkpoint_eeeeee_nnnnnnnnnnnn.pt сортируется по epoch/next. Сначала пишется .tmp, потом publish: MoveFileExW REPLACE_EXISTING|WRITE_THROUGH на Windows, rename иначе. Оставляются два последних опубликованных checkpoint; .tmp не считается checkpoint. Это снижает риск частичного файла, но не полноценная гарантия устойчивости ко всем сбоям питания. Автоматического fallback на предыдущий при повреждении последнего нет.

loadCheckpoint: InputArchive загружает на device, сравнивает signature, восстанавливает state, RNG, model, Adam, CPU RNG. Совместимость с более ранними отключёнными policy v1/v2 разрешена; активные несовместимые policy требуют явной миграции. GPU RNG отдельно не сохраняется: точная бит-в-бит воспроизводимость CUDA не гарантируется. Шаффл восстанавливается независимо — seed_seq(config.seed, state.epoch), новый mt19937 на каждую эпоху, одинаковая перестановка исходного отсортированного списка. Отдельный augmentationRng хранится в checkpoint.

exportCompleted: metrics.csv восстанавливается из history; epochWeights = weights/epoch_000001.pt и т.д.; unet_last.pt и unet_best.pt находятся в корне output dir, это веса для Predictor, не полный checkpoint. copyAtomic копирует в .tmp и публикует. Сохраняются веса всех завершённых эпох. verifyModel проверяет конечность параметров и вещественных буферов (в том числе BatchNorm) перед checkpoint, не все промежуточные градиенты.

## 6. Validation

model->eval переключает BatchNorm на сохранённые running statistics; NoGradGuard отключает построение графа autograd, это независимые операции. Аугментаций нет, параметры не обновляются. Для каждого батча loss умножается на его размер; hard mask = sigmoid(logits)>0.5. TP/FP/FN суммируются по всем батчам, итог Dice=2TP/(2TP+FP+FN), IoU=TP/(TP+FP+FN). Loss делится на число примеров. Так метрики micro, не среднее Dice по тайлам. Если нет положительных target/prediction, функция Dice/IoU возвращает NaN; trainModel проверяет конечность итоговых метрик. Лучшие веса выбираются по максимальному фактическому val Dice, независимо от delta scheduler.

## 7. Adaptive LR v3 (scheduleFor / applyLr)

Policy восстанавливается детерминированно по history, а не по wall-clock. Базовый LR 0.001, при активации initial=base*0.5=0.0005, min=base*0.03125=0.00003125, factor 0.5, patience 3, min delta 0.002 абсолютных единиц Dice (=0.2 процентного пункта), cooldown 1. reference = максимум Dice до активации; позже обновляется только при значимом улучшении Dice>reference+delta. stale увеличивается на эпохах без такого улучшения, 3 подряд — снижение LR. Следующая завершённая эпоха пропускает подсчёт stale (cooldown), но может обновить reference. LR никогда не ниже min, ранней остановки нет. learning_rates.csv хранит LR, использованный в каждой завершённой эпохе; plan.lr после расчёта — для следующей эпохи. applyLr обновляет и options каждой группы параметров Adam, и defaults.

При --adaptive на границе эпохи adaptive_from=state.epoch, при resume посреди эпохи — state.epoch+1, чтобы начатая эпоха закончилась на старом LR. Например, resume на 18-й (17 завершённых, next>0) => adaptive_from=18, 19-я начинается на 0.0005. Это было сделано для реального эксперимента автора. После активации режим сохраняется в checkpoint, даже без повторного флага. Максимум val Dice для best_epoch и reference значимого улучшения — разные величины.

## 8. trainModel: порядок действий и восстановление

Проверка конфига/устройства/непустых данных и output dir; manual_seed; модель, перенос на устройство, Adam; при resume загрузка самого нового checkpoint; проверка согласованности progress; при необходимости активация adaptive; восстановление LR, CSV и best/last; начальный checkpoint. Цикл каждой эпохи: train(), воспроизводимый shuffle, batches от state.next; каждые 100 batches лог (и на первом/последнем), каждые 500 batches (4000 примеров при batch 8) checkpoint, а также перед validation. stop_after_batches позволяет намеренно прервать smoke. После последнего train batch: средний loss, validation, ++epoch, next=0, loss_sum=0, обновление best, append history, пересчёт LR, сохранение epoch weights, checkpoint, затем экспорт CSV и best/last. Если сбой между train и validation, checkpoint с next=число train samples позволяет повторить только validation. Если сбой после checkpoint перед CSV, exportCompleted восстанавливает производные файлы при resume. В checkpoint нет состояния текущей незавершённой операции Adam; сохраняются только завершённые шаги. Лог tiles/s учитывает время текущей сессии, оценка оставшегося времени исключает ещё не выполненные validation; это не точный прогноз.

## 9. Защита и ограничения

Объяснить различия logits/probabilities/mask, loss и метрики, train/eval и no-grad, model weights vs checkpoint, роль Adam moments и RNG, shuffled batches, micro averaging, значение patience/delta/cooldown. Не называть best validation score независимым test. Проверить реальные metrics.csv и learning_rates.csv; текущие результаты 10.3H не требуют переобучения.
