using System.Buffers.Binary;
using System.Buffers.Text;
using System.Diagnostics;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;

namespace DC.Compute;

/// <summary>
/// Кооперативный многопоточный решатель Proof-of-Work с динамическим распределением
/// диапазонов nonce (chunking / work-stealing).
///
/// Ключевые отличия от базового <see cref="PowSolver"/>:
/// 1. Отсутствие «хвоста» (straggler problem): пока нерешённых задач много, воркеры работают
///    над разными задачами; когда в конце остаётся меньше задач, чем воркеров, свободные
///    потоки подключаются к оставшимся задачам и разбирают непересекающиеся диапазоны nonce.
/// 2. Оптимизация горячего цикла: префиксы формируются заранее, nonce инкрементируется
///    напрямую в ASCII-буфере (без форматирования числа делением на каждой итерации),
///    а проверка ведущих нулевых битов выполняется одной битовой операцией.
/// 3. Выделенные потоки (<see cref="TaskCreationOptions.LongRunning"/>) и явная привязка
///    к дорожкам телеметрии без задержек разогрева ThreadPool.
/// </summary>
public sealed class CooperativeChunkPowSolver : IPowSolver
{
    public const int TaskCount = 100;
    public const int MaximumDifficultyBits = 24;
    public const int MaximumWorkers = TaskCount;

    /// <summary>
    /// Размер одного пакета (чанка) значений nonce, выдаваемого воркеру за одну атомарную операцию.
    /// Достаточно велик, чтобы амортизировать расходы на Interlocked.Add и обновление телеметрии,
    /// и достаточно мал, чтобы минимизировать лишнюю работу при нахождении ответа другим потоком.
    /// </summary>
    private const int ChunkSize = 16_384;

    /// <summary>
    /// Битовая маска для периодической проверки отмены и статуса решения (каждые 512 итераций).
    /// Значение (2^n - 1) позволяет использовать быструю операцию побитового И вместо деления.
    /// </summary>
    private const int CheckIntervalMask = 511;

    /// <summary>
    /// Разделяемое состояние одной задачи Proof-of-Work.
    /// Поля изменяются атомарно (через Interlocked/Volatile) без блокировок (lock-free).
    /// </summary>
    private sealed class ChallengeState
    {
        /// <summary>Заранее закодированный в UTF-8 префикс вида "BSU-POW-1|{seed}|{taskId}|".</summary>
        public readonly byte[] Prefix;

        /// <summary>Следующий свободный начальный nonce для выдачи очередного чанка.</summary>
        public long NextNonce;

        /// <summary>Флаг завершения задачи: 0 — поиск продолжается, 1 — решение уже найдено.</summary>
        public int Solved;

        /// <summary>Количество воркеров, занятых этой задачей в данный момент (для балансировки).</summary>
        public int ActiveWorkers;

        /// <summary>Флаг однократной отправки уведомления о старте задачи в IProgress.</summary>
        public int StartedReported;

        public ChallengeState(byte[] prefix) => Prefix = prefix;
    }

    /// <summary>
    /// Асинхронно решает все 100 задач Proof-of-Work для заданных seed и сложности.
    /// </summary>
    public Task<PowResult> SolveAsync(string seed, int difficultyBits, int workerCount,
        IProgress<PowProgress>? progress, CancellationToken cancellationToken, PowTelemetry? telemetry = null)
    {
        // Валидация входных параметров в соответствии с контрактом IPowSolver
        if (seed is null || seed.Length != 6 || seed.Any(character => character is < '0' or > '9'))
            throw new ArgumentException("The seed must contain exactly six decimal digits (0–9).", nameof(seed));
        if (difficultyBits is < 1 or > MaximumDifficultyBits)
            throw new ArgumentOutOfRangeException(nameof(difficultyBits), "Difficulty must be between 1 and 24 bits.");
        if (workerCount is < 1 or > MaximumWorkers)
            throw new ArgumentOutOfRangeException(nameof(workerCount), "Worker count must be between 1 and 100.");

        // Запускаем координацию в фоновом потоке, чтобы не блокировать UI-поток WPF
        return Task.Run(async () =>
        {
            // Предварительно формируем UTF-8 префиксы для всех 100 задач,
            // чтобы не тратить время и память на их кодирование в горячем цикле.
            var states = new ChallengeState[TaskCount];
            for (int taskId = 0; taskId < TaskCount; taskId++)
            {
                byte[] prefix = Encoding.UTF8.GetBytes(FormattableString.Invariant($"BSU-POW-1|{seed}|{taskId}|"));
                states[taskId] = new ChallengeState(prefix);
            }

            var solutions = new PowSolution[TaskCount];
            int completed = 0;
            long totalAttempts = 0;

            var elapsed = Stopwatch.StartNew();
            telemetry?.Start();
            try
            {
                // Создаём ровно workerCount выделенных потоков (LongRunning), чтобы избежать
                // задержек алгоритма hill-climbing пула потоков при большом числе воркеров.
                var workers = new Task[workerCount];
                for (int workerId = 0; workerId < workerCount; workerId++)
                {
                    int localWorkerId = workerId;
                    workers[workerId] = Task.Factory.StartNew(
                        () => RunWorker(localWorkerId, difficultyBits, states, solutions,
                            ref completed, ref totalAttempts, progress, cancellationToken, telemetry),
                        cancellationToken,
                        TaskCreationOptions.LongRunning,
                        TaskScheduler.Default);
                }

                // Ожидаем завершения всех воркеров (или отмены через cancellationToken)
                await Task.WhenAll(workers).ConfigureAwait(false);
                elapsed.Stop();
                cancellationToken.ThrowIfCancellationRequested();

                return new PowResult(Array.AsReadOnly(solutions), elapsed.Elapsed,
                    Volatile.Read(ref completed), workerCount, Interlocked.Read(ref totalAttempts));
            }
            finally
            {
                // Гарантированно закрываем сессию телеметрии даже при отмене или исключении
                telemetry?.Finish();
            }
        }, cancellationToken);
    }

    /// <summary>
    /// Основной цикл одного воркера: выбирает наиболее подходящую нерешённую задачу,
    /// берёт пакеты nonce и ищет решение до тех пор, пока все 100 задач не будут решены.
    /// </summary>
    private static void RunWorker(
        int workerId,
        int difficultyBits,
        ChallengeState[] states,
        PowSolution[] solutions,
        ref int completed,
        ref long totalAttempts,
        IProgress<PowProgress>? progress,
        CancellationToken cancellationToken,
        PowTelemetry? telemetry)
    {
        while (Volatile.Read(ref completed) < TaskCount)
        {
            cancellationToken.ThrowIfCancellationRequested();

            int taskId = SelectNextTask(workerId, states);
            if (taskId < 0)
                break; // Все задачи уже решены

            ChallengeState state = states[taskId];

            // Регистрируем вход воркера в задачу для балансировки и телеметрии
            Interlocked.Increment(ref state.ActiveWorkers);
            int lane = telemetry?.BeginWork(taskId, workerId) ?? -1;

            try
            {
                // Отправляем уведомление о старте задачи в UI ровно один раз (первый вошедший воркер)
                if (Interlocked.CompareExchange(ref state.StartedReported, 1, 0) == 0)
                {
                    progress?.Report(new PowProgress(taskId, null,
                        Volatile.Read(ref completed), Interlocked.Read(ref totalAttempts)));
                }

                // Получаем и перебираем чанки nonce, пока задача не будет решена
                while (Volatile.Read(ref state.Solved) == 0)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    // Атомарно резервируем диапазон [chunkStart, chunkEnd) длиной ChunkSize
                    long chunkEnd = Interlocked.Add(ref state.NextNonce, ChunkSize);
                    long chunkStart = chunkEnd - ChunkSize;
                    if (chunkStart < 0)
                        throw new InvalidOperationException($"Task {taskId} exhausted search space.");

                    var (found, nonce, attempts) = SearchChunk(
                        state, (ulong)chunkStart, ChunkSize, difficultyBits, cancellationToken);

                    // Обновляем глобальный счётчик попыток и телеметрию один раз на весь чанк,
                    // чтобы не создавать конкуренцию на кэш-линии процессора при каждом хеше.
                    if (attempts > 0)
                    {
                        Interlocked.Add(ref totalAttempts, attempts);
                        telemetry?.AddAttempts(lane, taskId, attempts);
                    }

                    if (found)
                    {
                        // Атомарно фиксируем победу: только первый воркер, переключивший Solved 0 -> 1,
                        // записывает итоговое решение и обновляет счётчик завершённых задач.
                        if (Interlocked.Exchange(ref state.Solved, 1) == 0)
                        {
                            var solution = new PowSolution(taskId, nonce);
                            solutions[taskId] = solution;
                            telemetry?.Solved(taskId);
                            int recordedCompleted = Interlocked.Increment(ref completed);
                            progress?.Report(new PowProgress(taskId, solution,
                                recordedCompleted, Interlocked.Read(ref totalAttempts)));
                        }
                        break;
                    }
                }
            }
            finally
            {
                // Обязательно освобождаем дорожку телеметрии и уменьшаем число активных воркеров
                telemetry?.EndWork(lane);
                Interlocked.Decrement(ref state.ActiveWorkers);
            }
        }
    }

    /// <summary>
    /// Выбирает следующую нерешённую задачу для воркера.
    /// Стратегия:
    /// 1. Начинает обход со смещения workerId, чтобы разные воркеры не сталкивались на одной задаче.
    /// 2. Если есть свободная задача (ActiveWorkers == 0), сразу берёт её (нулевое дублирование).
    /// 3. Иначе (в «хвосте» вычислений) выбирает нерешённую задачу с минимальным числом воркеров.
    /// </summary>
    private static int SelectNextTask(int workerId, ChallengeState[] states)
    {
        int start = workerId % TaskCount;
        int bestTask = -1;
        int bestWorkers = int.MaxValue;

        for (int offset = 0; offset < TaskCount; offset++)
        {
            int idx = (start + offset) % TaskCount;
            ChallengeState candidate = states[idx];
            if (Volatile.Read(ref candidate.Solved) != 0)
                continue;

            int active = Volatile.Read(ref candidate.ActiveWorkers);
            if (active == 0)
                return idx;

            if (active < bestWorkers)
            {
                bestWorkers = active;
                bestTask = idx;
            }
        }

        return bestTask;
    }

    /// <summary>
    /// Перебирает диапазон [chunkStart, chunkStart + count) на стеке без аллокаций в куче.
    /// </summary>
    private static (bool Found, ulong Nonce, long Attempts) SearchChunk(
        ChallengeState state,
        ulong chunkStart,
        int count,
        int difficultyBits,
        CancellationToken cancellationToken)
    {
        byte[] prefix = state.Prefix;
        int prefixLen = prefix.Length;

        // Буфер на стеке: префикс (~22 байта) + до 20 десятичных цифр ulong спокойно помещаются в 64 байта
        Span<byte> buffer = stackalloc byte[64];
        prefix.AsSpan().CopyTo(buffer);

        // Форматируем только начальное число чанка; все последующие числа в чанке
        // будем получать быстрым посимвольным инкрементом (ASCII-одометром).
        if (!Utf8Formatter.TryFormat(chunkStart, buffer[prefixLen..], out int digits))
            throw new InvalidOperationException("Could not encode the nonce.");

        int msgLen = prefixLen + digits;
        Span<byte> hash = stackalloc byte[32];
        long attempts = 0;

        for (int i = 0; i < count; i++)
        {
            // Периодически (раз в 512 хешей) проверяем, не решил ли задачу соседний воркер
            // и не запрошена ли отмена пользователем.
            if ((i & CheckIntervalMask) == 0)
            {
                if (Volatile.Read(ref state.Solved) != 0)
                    return (false, 0, attempts);
                cancellationToken.ThrowIfCancellationRequested();
            }

            // Вычисляем SHA-256 напрямую в стековый буфер без создания массивов в куче
            SHA256.HashData(buffer[..msgLen], hash);
            attempts++;

            // Читаем первые 4 байта хеша как 32-битное big-endian число и считаем ведущие нули
            // аппаратной инструкцией (LZCNT) вместо побайтового цикла. Так как сложность <= 24,
            // первых 32 бит всегда достаточно для точной проверки.
            uint top32 = BinaryPrimitives.ReadUInt32BigEndian(hash);
            if (BitOperations.LeadingZeroCount(top32) >= difficultyBits)
                return (true, chunkStart + (ulong)i, attempts);

            // Инкремент десятичного ASCII-числа в буфере (в 90% случаев меняется только последний байт)
            if (i + 1 < count)
            {
                int pos = msgLen - 1;
                while (pos >= prefixLen && buffer[pos] == (byte)'9')
                {
                    buffer[pos] = (byte)'0';
                    pos--;
                }

                if (pos >= prefixLen)
                {
                    buffer[pos]++;
                }
                else
                {
                    // Перенос переполнил старший разряд (например, 999 -> 1000):
                    // все текущие разряды уже обнулены в '0', поэтому ставим '1' в начало и '0' в конец.
                    buffer[prefixLen] = (byte)'1';
                    buffer[msgLen] = (byte)'0';
                    msgLen++;
                }
            }
        }

        return (false, 0, attempts);
    }
}
