# GitHub sync — рабочая памятка

Это приватный репозиторий **существующего локального проекта**. GitHub не синхронизирует файловую систему без команд Git. **Не запускать `git init` заново, не делать force-push и не скачивать другой репозиторий поверх проекта.**

## 1. Проверка в Git Bash (из корня репозитория)

```bash
cd /d/progect/BuildingDetectorStudio
git status --short
git branch --show-current
git remote -v
git check-ignore -v study/OpenCVPractice/main.cpp || true
```

Если `.gitignore` содержит `study/` — удалить **только это правило**, чтобы учебные исходники отслеживались. Не добавлять `build/`, большие личные фотографии, датасеты, веса и временные выходные PNG. **В старом архиве исходного `OpenCVPractice/` есть результаты запуска `cmake -B .` прямо в каталоге с кодом (`CMakeCache.txt`, `CMakeFiles/`, `.vcxproj`, `.slnx`). Не коммитить их!** Исключить через `.gitignore` (`CMakeCache.txt`, `CMakeFiles/`, `cmake_install.cmake`, `*.vcxproj`, `*.vcxproj.filters`, `*.slnx`), либо аккуратно удалить только сгенерированные файлы после проверки. Проверить список перед коммитом.

## 2. Добавление планов

Из архива `IMG2_GitHub_Docs.zip` распаковать **папку `docs/` в корень существующего BuildingDetectorStudio**. Документы дополняют проект; существующий README/код/`.git` не заменять.

```bash
git add docs/IMG2_SPEC_V2_2026-10-17.md docs/ROADMAP_A_B_C.md docs/PROGRESS.md docs/GIT_WORKFLOW.md .gitignore
git status --short
git commit -m "docs: save IMG2 roadmap A B and attention study"
```

Если учебные исходники из `study/` ещё не отслеживаются, добавь **только известные исходники**, не всю папку вслепую:

```bash
git add study/1/CMakeLists.txt study/1/main.cpp study/1/regtangl.cpp study/1/regtangl.h study/1/tests/rectangle_test.cpp
git add study/OpenCVPractice/CMakeLists.txt study/OpenCVPractice/main.cpp
git diff --cached --stat
# После проверки списка:
git commit -m "study: track C++ and OpenCV exercises"
```

Если к этому моменту у тебя добавились другие исходники, включи их адресно; не копируй чужие бинарные или личные данные.

## 3. Создание remote

Через GitHub → New repository: имя `BuildingDetectorStudio`, видимость **Private**, **не** добавлять README/.gitignore/license (история уже существует локально). Затем:

```bash
git remote -v
# Только если origin ещё НЕ существует:
git remote add origin https://github.com/OWNER/BuildingDetectorStudio.git
git push -u origin main
```

Заменить `OWNER` на реальный GitHub login/организацию, под которой создан repo. Если origin уже есть — сначала сверить его URL и ветку, не добавлять заново и не переписывать вслепую.

Альтернатива при установленном `gh` и отсутствии origin:

```bash
gh auth status
gh repo create BuildingDetectorStudio --private --source=. --remote=origin --push
```

## 4. Каждый день

```bash
git status --short
git add docs/PROGRESS.md  # + конкретные изменённые исходные файлы
git commit -m "progress: update current stage"
git push
```

Из другого компьютера перед правками: убедиться, что рабочая директория чистая, затем `git pull --ff-only`. В новых чатах давать ссылку на приватный repo и просить прочитать актуальные файлы `docs/IMG2_SPEC_V2_2026-10-17.md`, `docs/ROADMAP_A_B_C.md`, `docs/PROGRESS.md`.
