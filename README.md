# ЛР1 — LLM inference & serving (RTX 5070 Ti)

Реализация инфраструктуры трёх экспериментов ЛР1 поверх каркаса ЛР0: OpenAI-compatible streaming client, измерение TTFT/TPOT/E2E, генерация prompt заданной токенной длины, нагрузочный тест с closed-loop клиентами, сбор vLLM metrics, MLflow, артефакты и графики.

**Эксперименты здесь не запускались:** для них требуется локальный сервер модели на вашей RTX 5070 Ti. Никаких синтетических результатов в проект не добавлено.

## Профиль оборудования

Рекомендуемый основной профиль по ТЗ:
- GPU: NVIDIA GeForce RTX 5070 Ti, обычно 16 GB VRAM (проверьте фактический объём через `nvidia-smi`);
- сервер: vLLM под Linux / WSL2 Ubuntu;
- модель: `Qwen/Qwen3-4B-Instruct-2507`, FP16;
- контекст: 32768;
- API: `http://127.0.0.1:8000/v1`.

RTX 5070 Ti — Blackwell (compute capability 12.0). Установите свежую версию vLLM/CUDA, содержащую поддержку вашей карты. Не фиксируйте старый wheel из чужого туториала: совместимость зависит от драйвера, CUDA и сборки vLLM. Самый простой воспроизводимый вариант — актуальный официальный Docker image vLLM на Linux/WSL2 с NVIDIA Container Toolkit. Нативный Windows для vLLM не является рекомендуемой средой.

FP16 веса 4B-модели занимают ориентировочно 8 GB без учёта runtime/активаций/KV-cache. При 16 GB VRAM vLLM может потребовать уменьшить `gpu-memory-utilization` или `max-model-len`, если запуск не помещается. Не скрывайте это в отчёте: сохраните лог и фактическую ёмкость KV cache. Сначала пробуйте параметры из `server/start_vllm.sh`; при OOM уменьшайте `max-model-len` до 16384, фиксируя отклонение от ТЗ. Для полного эксперимента 1 на GPU требуется запрос 16384 + системный/шаблонный overhead, поэтому сервер должен реально принять такой prompt.

## 1. Установка проекта

Требуется Python 3.10+ (рекомендуется 3.11) и Git.

```bash
python -m venv .venv
# Linux / WSL:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

Установите CUDA-enabled PyTorch, подходящий вашей системе, если pip установил CPU-only wheel. Проверьте:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
nvidia-smi
```

## 2. Запуск vLLM (Linux / WSL2)

В отдельном терминале:
```bash
bash server/start_vllm.sh
```
Скрипт по умолчанию использует:
- `--dtype half`
- `--max-model-len 32768`
- `--enable-auto-tool-choice --tool-call-parser hermes`
- `--port 8000`
- prefix caching включён по умолчанию.

Для эксперимента 1 ТЗ требует выключить prefix caching. Остановите сервер и запустите:
```bash
VLLM_PREFIX_CACHING=0 bash server/start_vllm.sh
```
Для опыта с кешированием остановите сервер и запустите с `VLLM_PREFIX_CACHING=1`.

При проблемах с памятью:
```bash
MAX_MODEL_LEN=16384 GPU_MEMORY_UTILIZATION=0.90 bash server/start_vllm.sh
```
Это уже изменённый профиль: укажите его в `server/passport.yaml` и отчёте. Не запускайте два сервера одновременно.

Проверка:
```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/metrics | head
```
Сохраните полный лог vLLM в `server/logs/vllm.log`. Строки `GPU KV cache size` и `Maximum concurrency ...` нужны для паспорта.

## 3. Подготовка данных

```bash
python prepare_data.py
```
Скачивается Project Gutenberg #1342 (Pride and Prejudice), создаются `data/pride_and_prejudice.txt` и `data/manifest.json` с SHA-256, URL, размером и версией токенизатора. Текст — общественное достояние.

Токенизация выполняется токенизатором именно модели. В начале каждого prompt находится уникальный request label, далее инструкция и ровно заданный фрагмент книги. Итоговое число prompt tokens после chat template проверяется серверным `usage.prompt_tokens`; целевые длины входа приблизительны из-за длины метки/шаблона и подтверждаются usage.

## 4. Проверки реализации

```bash
pytest -q
python check_endpoint.py
```
`check_endpoint.py` выполняет тесты TTFT/TPOT арифметики, точной длины ответа 64 токена с `ignore_eos`, повторного запроса temperature=0 и доступности endpoint. Это короткие sanity checks, не входят в экспериментальные выборки.

## 5. Эксперименты

Перед началом заполните `reports/forecast.md`, закоммитьте его, затем запускайте серии.

### Эксперимент 1 — длина запроса / TTFT

Выключить prefix caching на сервере:
```bash
VLLM_PREFIX_CACHING=0 bash server/start_vllm.sh
python run_experiment.py --experiment exp1 --repeats 5
```
Длины GPU: 256, 1024, 4096, 8192, 16384; ответ 16 токенов. По пять измерений на длину, запросы последовательные. После первой части перезапустите сервер с prefix caching и выполните:
```bash
VLLM_PREFIX_CACHING=1 bash server/start_vllm.sh
python run_experiment.py --experiment exp1_cache --repeats 3
```
Одинаковый prompt без уникальной метки для cache trial; сравните второй/первый TTFT. Этот cache subexperiment намеренно повторяет один prefix.

### Эксперимент 2 — длина ответа / TPOT

```bash
python run_experiment.py --experiment exp2 --repeats 5
```
Prompt 1024 токена; ответы 16, 64, 256, 1024; `ignore_eos=True`, `min_tokens=max_tokens`; по 5 запросов на длину. Скрипт проверяет `usage.completion_tokens` и отмечает mismatch.

### Эксперимент 3 — нагрузка

В `configs/experiment.yaml` заданы пределы GPU из ТЗ: p90 TTFT <= 2 s, median TPOT <= 0.1 s. Уровни 1,2,4,8,16,32 клиентов; на уровень max(16,4*c) запросов; каждый клиент отправляет следующий запрос после завершения предыдущего (closed-loop). Каждый запрос уникален, 1024 input / 128 output.

```bash
python run_experiment.py --experiment exp3
```
Уровни выполняются по возрастанию. Для каждого сохраняются server `/metrics` до и после. Если 32 клиента создают нестабильность/ошибки — это результат, не удаляйте неудачные записи.

## 6. Сводка и MLflow

```bash
python make_report.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
```
Все измерения append-only записываются в `runs/<run_id>/results.jsonl` после каждого запроса. При аварии уже завершённые строки остаются. `metrics.json` строится из JSONL, графики — только из сохранённых результатов. MLflow run и артефакты создаются автоматически.

## 7. Формулы и оговорки

- TTFT = t_first_text - t0.
- TPOT = (t_last_text - t_first_text) / (completion_tokens - 1).
- E2E = t_last_text - t0.
- Output throughput = сумма completion_tokens / wall time уровня.
- Requests/s = число завершённых запросов / wall time уровня.
- Goodput = запросы, одновременно удовлетворившие `TTFT <= 2s` и `TPOT <= 100ms`, / wall time.
- Времена измеряются клиентом через `time.perf_counter()`. На стороне клиента `t0` непосредственно перед отправкой; t1/tN на получении первого/последнего фрагмента с текстом. Usage chunk не считается текстовым токеном.
- Сетевой/HTTP overhead входит в клиентский TTFT и E2E.
- Первые прогревочные запросы помечаются `warmup=true` и исключаются из сводной статистики.
- В concurrency эксперименте throughput denominator — от старта первой отправки до получения последнего ответа на уровне.
- Метрики `/metrics` являются снимками до/после, не временным профилем.
- Сервер может объединять несколько токенов в один chunk; TPOT рассчитывается по usage tokens, не по количеству chunks.
- `ignore_eos` и `min_tokens` передаются через `extra_body`; фактическая длина проверяется через usage.
- Prefix caching: в exp1 каждый prompt уникален и метка в начале предотвращает cache hit; cache subexperiment повторяет один и тот же prompt.
- Для GPU KV cache формула Qwen3-4B: 2 * 36 layers * 8 KV heads * 128 head_dim * 2 bytes = 147456 bytes/token ≈ 144 KiB/token. Используйте фактическую конфигурацию модели из Hugging Face и серверный лог. Для 8*4000 tokens: около 4.5 GiB KV-cache (при указанной архитектуре и FP16 cache).

## 8. Сдача

- `server/passport.yaml`, `endpoint.yaml`, серверный лог/команда;
- `data/manifest.json` и SHA-256 текста;
- код измерителя/генератора;
- `runs/*/results.jsonl`, metrics, MLflow DB/artifacts;
- графики и таблицы `reports/generated/`;
- заполненный отчёт `reports/report_template.md` (3–4 страницы).

Числа из консоли вручную не переносить: таблицы и рисунки формируются `make_report.py`.
