using System.Globalization;
using System.Text.Json;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Llavon.Lora;

public static class Trainer {
    internal readonly record struct TrainingMode(
        bool ValidatesEveryEpoch,
        bool RepeatsUntilRemembered,
        bool MasksCorrectPositions) {
        public bool ShouldContinue(long epoch, int epochs, bool remembered) =>
            RepeatsUntilRemembered ? !remembered : epoch < epochs;
    }

    internal static TrainingMode ResolveTrainingMode(
        bool trainUntilRemembered,
        bool onlyTrainIncorrect) => new(
            trainUntilRemembered || onlyTrainIncorrect,
            trainUntilRemembered,
            onlyTrainIncorrect);

    public static long CountIncorrectPredictions(Tensor logits, TrainingBatch batch) =>
        EvaluatePredictions(logits, batch).IncorrectPredictions;

    internal static bool[][] FindIncorrectPredictionPositions(Tensor logits, TrainingBatch batch) =>
        EvaluatePredictions(logits, batch).IncorrectPositions;

    private static (long IncorrectPredictions, bool[][] IncorrectPositions) EvaluatePredictions(
        Tensor logits,
        TrainingBatch batch) {
        if (logits.dim() != 3 || logits.shape[0] != batch.Labels.shape[0] ||
            logits.shape[1] != batch.Labels.shape[1])
            throw new ArgumentException("logits and labels shapes do not match");
        var positions = LossPositions.Collect(batch);
        if (positions.Count == 0)
            return (0, positions.EmptyIncorrectPositions());
        using var scope = torch.NewDisposeScope();
        return EvaluatePositions(SelectPositionLogits(logits, positions), positions);
    }

    private static (long IncorrectPredictions, bool[][] IncorrectPositions) EvaluatePositions(
        Tensor positionLogits,
        LossPositions positions) {
        var predicted = new long[positions.Count];
        using (var scope = torch.NewDisposeScope()) {
            var candidateRows = positions.CandidateRows();
            if (candidateRows.Length != 0) {
                var (logits, ids) = CandidateLogits(positionLogits, positions, candidateRows);
                var chosen = ids.gather(1, logits.argmax(1, keepdim: true)).squeeze(1)
                    .cpu().data<long>().ToArray();
                for (var index = 0; index < candidateRows.Length; ++index)
                    predicted[candidateRows[index]] = chosen[index];
            }
            var fullRows = positions.FullVocabularyRows();
            if (fullRows.Length != 0) {
                var rows = torch.tensor(fullRows, dtype: ScalarType.Int64, device: positionLogits.device);
                var chosen = positionLogits.index_select(0, rows).argmax(1).cpu().data<long>().ToArray();
                for (var index = 0; index < fullRows.Length; ++index)
                    predicted[fullRows[index]] = chosen[index];
            }
        }

        var incorrectPositions = positions.EmptyIncorrectPositions();
        long incorrectPredictions = 0;
        for (var index = 0; index < positions.Count; ++index) {
            if (predicted[index] == positions.Labels[index])
                continue;
            ++incorrectPredictions;
            incorrectPositions[positions.Samples[index]][positions.SamplePositions[index]] = true;
        }
        return (incorrectPredictions, incorrectPositions);
    }

    internal static int[] SelectSamplesForTraining(
        IReadOnlyList<int> order,
        IReadOnlyList<bool[]> incorrectPositions) =>
        order.Where(index => incorrectPositions[index].Any(incorrect => incorrect)).ToArray();

    public static Tensor CandidateConstrainedLoss(Tensor logits, TrainingBatch batch) {
        if (logits.dim() != 3 || batch.Labels.dim() != 2 || batch.LossWeights.dim() != 2)
            throw new ArgumentException("invalid logits or batch rank");
        if (logits.shape[0] != batch.Labels.shape[0] || logits.shape[1] != batch.Labels.shape[1])
            throw new ArgumentException("logits and labels shapes do not match");
        if (batch.AttentionMask.shape[0] != logits.shape[0] || batch.AttentionMask.shape[1] != logits.shape[1] ||
            batch.LossWeights.shape[0] != logits.shape[0] || batch.LossWeights.shape[1] != logits.shape[1] ||
            batch.CandidateMasks.Count != logits.shape[0] ||
            batch.CandidateMasks.Any(row => row.Count != logits.shape[1]) ||
            batch.Placements.Any(placement => placement.Row >= logits.shape[0] ||
                placement.Offset + placement.Length > logits.shape[1]))
            throw new ArgumentException("batch fields do not have matching shapes");

        var positions = LossPositions.Collect(batch);
        return positions.Count == 0
            ? logits.sum() * 0
            : PositionLoss(SelectPositionLogits(logits, positions), positions);
    }

    private static Tensor SelectPositionLogits(Tensor logits, LossPositions positions) {
        var indices = torch.tensor(positions.FlatIndices, dtype: ScalarType.Int64, device: logits.device);
        return logits.reshape(-1, logits.shape[2]).index_select(0, indices);
    }

    private static Tensor PositionLoss(Tensor positionLogits, LossPositions positions) {
        var device = positionLogits.device;
        var numerators = new List<Tensor>(2);
        var candidateRows = positions.CandidateRows();
        if (candidateRows.Length != 0) {
            var (logits, _) = CandidateLogits(positionLogits, positions, candidateRows);
            var targets = TargetLogits(positionLogits, positions, candidateRows);
            numerators.Add(((logits.logsumexp(1) - targets) * RowWeights(positions, candidateRows, device)).sum());
        }
        var fullRows = positions.FullVocabularyRows();
        if (fullRows.Length != 0) {
            var rows = torch.tensor(fullRows, dtype: ScalarType.Int64, device: device);
            var logits = positionLogits.index_select(0, rows).to_type(ScalarType.Float32);
            var targets = TargetLogits(positionLogits, positions, fullRows);
            numerators.Add(((logits.logsumexp(1) - targets) * RowWeights(positions, fullRows, device)).sum());
        }
        var totalWeight = positions.Weights.Sum(weight => (double)weight);
        return torch.stack(numerators).sum() / totalWeight;
    }

    private static Tensor TargetLogits(Tensor positionLogits, LossPositions positions, long[] rows) {
        var device = positionLogits.device;
        var rowTensor = torch.tensor(rows, dtype: ScalarType.Int64, device: device);
        var labels = torch.tensor(rows.Select(row => positions.Labels[row]).ToArray(),
            dtype: ScalarType.Int64, device: device);
        return positionLogits.index_select(0, rowTensor).gather(1, labels.unsqueeze(1)).squeeze(1)
            .to_type(ScalarType.Float32);
    }

    private static Tensor RowWeights(LossPositions positions, long[] rows, Device device) =>
        torch.tensor(rows.Select(row => positions.Weights[row]).ToArray(), dtype: ScalarType.Float32, device: device);

    private static (Tensor Logits, Tensor Ids) CandidateLogits(
        Tensor positionLogits,
        LossPositions positions,
        IReadOnlyList<long> candidateRows) {
        var maximumCandidates = candidateRows.Max(row => positions.Candidates[row]!.Length);
        var candidateIds = new long[candidateRows.Count, maximumCandidates];
        var padding = new bool[candidateRows.Count, maximumCandidates];
        for (var index = 0; index < candidateRows.Count; ++index) {
            var candidates = positions.Candidates[candidateRows[index]]!;
            for (var column = 0; column < maximumCandidates; ++column) {
                candidateIds[index, column] = candidates[Math.Min(column, candidates.Length - 1)];
                padding[index, column] = column >= candidates.Length;
            }
        }
        var device = positionLogits.device;
        var rows = torch.tensor(candidateRows.ToArray(), dtype: ScalarType.Int64, device: device);
        var ids = torch.tensor(candidateIds, dtype: ScalarType.Int64, device: device);
        var logits = positionLogits.index_select(0, rows).gather(1, ids)
            .to_type(ScalarType.Float32)
            .masked_fill(torch.tensor(padding, dtype: ScalarType.Bool, device: device), float.NegativeInfinity);
        return (logits, ids);
    }

    private sealed class LossPositions {
        public required long[] FlatIndices { get; init; }
        public required int[] Samples { get; init; }
        public required int[] SamplePositions { get; init; }
        public required long[] Labels { get; init; }
        public required float[] Weights { get; init; }
        public required long[]?[] Candidates { get; init; }
        public required int[] SampleLengths { get; init; }
        public int Count => Labels.Length;

        public static LossPositions Collect(TrainingBatch batch) {
            var sequence = (int)batch.Labels.shape[1];
            var labels = batch.Labels.cpu().data<long>().ToArray();
            var weights = batch.LossWeights.cpu().to_type(ScalarType.Float32).data<float>().ToArray();
            var attention = batch.AttentionMask.cpu().data<bool>().ToArray();
            var flat = new List<long>();
            var selectedSamples = new List<int>();
            var selectedPositions = new List<int>();
            var selectedLabels = new List<long>();
            var selectedWeights = new List<float>();
            var selectedCandidates = new List<long[]?>();
            for (var sample = 0; sample < batch.Placements.Count; ++sample) {
                var (row, offset, length) = batch.Placements[sample];
                for (var position = 1; position < length; ++position) {
                    var column = offset + position;
                    var index = (long)row * sequence + column;
                    if (labels[index] == -100 || weights[index] <= 0 || !attention[index])
                        continue;
                    flat.Add(index - 1);
                    selectedSamples.Add(sample);
                    selectedPositions.Add(position);
                    selectedLabels.Add(labels[index]);
                    selectedWeights.Add(weights[index]);
                    selectedCandidates.Add(batch.CandidateMasks[row][column]);
                }
            }
            return new LossPositions {
                FlatIndices = [.. flat],
                Samples = [.. selectedSamples],
                SamplePositions = [.. selectedPositions],
                Labels = [.. selectedLabels],
                Weights = [.. selectedWeights],
                Candidates = [.. selectedCandidates],
                SampleLengths = batch.Placements.Select(placement => placement.Length).ToArray()
            };
        }

        public long[] CandidateRows() =>
            Enumerable.Range(0, Count).Where(index => Candidates[index] is not null).Select(index => (long)index).ToArray();

        public long[] FullVocabularyRows() =>
            Enumerable.Range(0, Count).Where(index => Candidates[index] is null).Select(index => (long)index).ToArray();

        public bool[][] EmptyIncorrectPositions() =>
            SampleLengths.Select(length => new bool[length]).ToArray();

        public Tensor SelectHidden(Tensor hidden) {
            var indices = torch.tensor(FlatIndices, dtype: ScalarType.Int64, device: hidden.device);
            return hidden.reshape(-1, hidden.shape[2]).index_select(0, indices);
        }
    }

    private static Tensor TrainingLoss(LlamaForCausalLm model, TrainingBatch batch, Device device) {
        using var deviceTokens = batch.Tokens.to(device);
        using var layout = batch.Layout(device);
        var hidden = model.HiddenStates(deviceTokens, layout);
        var positions = LossPositions.Collect(batch);
        return positions.Count == 0
            ? hidden.sum() * 0
            : PositionLoss(model.ProjectVocabulary(positions.SelectHidden(hidden)), positions);
    }

    private static bool[][] IncorrectPredictionPositions(
        LlamaForCausalLm model, TrainingBatch batch, Device device) {
        var positions = LossPositions.Collect(batch);
        if (positions.Count == 0)
            return positions.EmptyIncorrectPositions();
        using var scope = torch.NewDisposeScope();
        using var deviceTokens = batch.Tokens.to(device);
        using var layout = batch.Layout(device);
        var hidden = model.HiddenStates(deviceTokens, layout);
        return EvaluatePositions(model.ProjectVocabulary(positions.SelectHidden(hidden)), positions)
            .IncorrectPositions;
    }

    public static void Train(TrainConfig config) {
        // An alternative libtorch has to be loaded before TorchSharp initialises
        // its own native backend.
        TorchNativeLibraries.Initialize(null, config.Device);
        var modelConfig = ModelConfig.Load(config.ModelConfigPath);
        config.Validate(modelConfig);
        // Drop candidate constraints at load time so loss and validation both
        // use the full vocabulary when candidate loss is disabled.
        var samples = Dataset.LoadJsonLines(
            config.TrainDataPath, modelConfig.VocabSize, config.MaxSequenceLength, config.UseCandidateLoss);
        if (config.TrainUntilRemembered) {
            var conflicts = Dataset.CountConflictingTargets(samples);
            if (conflicts != 0) {
                Console.Error.WriteLine(
                    $"warning: training data has {conflicts} conflicting input target(s)");
                throw new InvalidDataException(
                    "train-until-remembered cannot continue because the same input has different answers");
            }
        }

        torch.manual_seed(config.Seed);
        var device = DeviceSelection.Resolve(config.Device);
        var dtype = ResolveDType(config.DType);
        if (device.type == DeviceType.CPU && dtype != ScalarType.Float32)
            throw new ArgumentException("CPU training requires --dtype float32");
        if (device.type == DeviceType.MPS && dtype != ScalarType.Float32)
            throw new ArgumentException("MPS training requires --dtype float32");

        Console.WriteLine($"loading base checkpoint from {config.ModelPath}");
        using var model = new LlamaForCausalLm(
            modelConfig, config.Rank, config.Alpha, config.Dropout, config.TargetModules);
        model.LoadBaseWeights(config.ModelPath);
        if (config.ResumeAdapterDirectory is not null)
            model.LoadPeftAdapter(config.ResumeAdapterDirectory);
        model.to(device, dtype);
        model.train();

        var trainable = model.TrainableParameters();
        if (trainable.Length == 0)
            throw new InvalidOperationException("selected target modules produced no trainable parameters");
        var trainableCount = trainable.Sum(parameter => parameter.numel());
        using var optimizer = torch.optim.AdamW(
            trainable,
            lr: config.LearningRate,
            weight_decay: config.WeightDecay);

        var order = Enumerable.Range(0, samples.Count).ToArray();
        var random = new Random(unchecked((int)config.Seed));
        var batchesPerEpoch = (samples.Count + config.BatchSize - 1) / config.BatchSize;
        var updatesPerEpoch = (batchesPerEpoch + config.GradientAccumulationSteps - 1) /
                              config.GradientAccumulationSteps;
        var totalSteps = config.MaxSteps > 0
            ? config.MaxSteps
            : config.TrainUntilRemembered
                ? long.MaxValue
                : (long)updatesPerEpoch * config.Epochs;
        var totalStepsLabel = config.TrainUntilRemembered && config.MaxSteps < 0
            ? "until-remembered"
            : totalSteps.ToString(CultureInfo.InvariantCulture);

        Console.WriteLine(
            $"samples={samples.Count} trainable_parameters={trainableCount} optimizer_steps={totalStepsLabel} " +
            $"device={device} dtype={config.DType}");

        Directory.CreateDirectory(config.OutputDirectory);
        optimizer.zero_grad();
        long globalStep = 0;
        var accumulated = 0;
        double accumulatedLoss = 0;
        double lastMeanLoss = 0;
        bool[][]? incorrectPositions = null;
        var remembered = false;
        var trainingMode = ResolveTrainingMode(
            config.TrainUntilRemembered, config.OnlyTrainIncorrect);
        if (trainingMode.ValidatesEveryEpoch) {
            incorrectPositions = FindIncorrectPredictionPositions(
                model, samples, config.BatchSize, config.PadTokenId, config.MaxSequenceLength, device, 0);
            var incorrect = CountIncorrectSamples(incorrectPositions);
            remembered = incorrect == 0;
            WriteValidationResult(config, remembered, incorrect, 0);
        }

        for (long epoch = 0;
             trainingMode.ShouldContinue(epoch, config.Epochs, remembered) &&
             globalStep < totalSteps;
             ++epoch) {
            if (config.Shuffle)
                Shuffle(order, random);

            var epochOrder = incorrectPositions is null
                ? order
                : SelectSamplesForTraining(order, incorrectPositions);
            for (var begin = 0; begin < epochOrder.Length && globalStep < totalSteps; begin += config.BatchSize) {
                var end = Math.Min(epochOrder.Length, begin + config.BatchSize);
                var indices = epochOrder[begin..end];
                using var batch = Dataset.MakePackedBatch(
                    samples,
                    indices,
                    config.PadTokenId,
                    config.MaxSequenceLength,
                    trainingMode.MasksCorrectPositions ? incorrectPositions : null);
                double lossValue;
                using (var scope = torch.NewDisposeScope()) {
                    var loss = TrainingLoss(model, batch, device);
                    lossValue = loss.item<float>();
                    loss.backward();
                }
                accumulatedLoss += lossValue;
                ++accumulated;

                var epochEnd = end == epochOrder.Length;
                if (accumulated < config.GradientAccumulationSteps && !epochEnd)
                    continue;

                var learningRate = ScheduledLearningRate(config, globalStep);
                foreach (var group in optimizer.ParamGroups)
                    group.LearningRate = learningRate;
                AverageAccumulatedGradients(trainable, accumulated);
                if (config.MaxGradientNorm > 0)
                    torch.nn.utils.clip_grad_norm_(trainable, config.MaxGradientNorm);
                optimizer.step();
                optimizer.zero_grad();
                ++globalStep;

                lastMeanLoss = accumulatedLoss / accumulated;
                Console.WriteLine(
                    $"step={globalStep}/{totalStepsLabel} epoch={epoch + 1} " +
                    $"loss={lastMeanLoss.ToString("G9", CultureInfo.InvariantCulture)} " +
                    $"lr={learningRate.ToString("G9", CultureInfo.InvariantCulture)}");
                accumulated = 0;
                accumulatedLoss = 0;

                if (config.SaveEvery > 0 && globalStep % config.SaveEvery == 0) {
                    var checkpoint = Path.Combine(config.OutputDirectory, $"checkpoint-{globalStep}");
                    model.SavePeftAdapter(checkpoint, config.ModelPath);
                    WriteTrainingState(checkpoint, globalStep, lastMeanLoss, learningRate);
                }
            }

            if (trainingMode.ValidatesEveryEpoch) {
                incorrectPositions = FindIncorrectPredictionPositions(
                    model, samples, config.BatchSize, config.PadTokenId, config.MaxSequenceLength, device, epoch + 1);
                var incorrect = CountIncorrectSamples(incorrectPositions);
                remembered = incorrect == 0;
                WriteValidationResult(config, remembered, incorrect, epoch + 1);
            }
        }

        if (config.TrainUntilRemembered && !remembered)
            throw new InvalidOperationException(
                $"max steps reached with training targets still incorrect ({globalStep} steps)");

        model.SavePeftAdapter(config.OutputDirectory, config.ModelPath);
        var finalLearningRate = ScheduledLearningRate(config, Math.Max(0, globalStep - 1));
        WriteTrainingState(config.OutputDirectory, globalStep, lastMeanLoss, finalLearningRate);
        Console.WriteLine($"adapter saved to {config.OutputDirectory}");
    }

    private static bool[][] FindIncorrectPredictionPositions(
        LlamaForCausalLm model,
        IReadOnlyList<TrainingSample> samples,
        int batchSize,
        long padTokenId,
        long rowCapacity,
        Device device,
        long epoch) {
        model.eval();
        try {
            Console.WriteLine($"validating=0/{samples.Count} epoch={epoch}");
            using var noGrad = torch.no_grad();
            var incorrect = samples
                .Select(sample => new bool[sample.Tokens.Length])
                .ToArray();
            for (var begin = 0; begin < samples.Count; begin += batchSize) {
                var end = Math.Min(samples.Count, begin + batchSize);
                var indices = Enumerable.Range(begin, end - begin).ToArray();
                using var batch = Dataset.MakePackedBatch(samples, indices, padTokenId, rowCapacity);
                var batchIncorrect = IncorrectPredictionPositions(model, batch, device);
                for (var sample = 0; sample < batchIncorrect.Length; ++sample)
                    incorrect[begin + sample] = batchIncorrect[sample];
                Console.WriteLine($"validating={end}/{samples.Count} epoch={epoch}");
            }
            return incorrect;
        } finally {
            model.train();
        }
    }

    private static long CountIncorrectSamples(IEnumerable<bool[]> incorrectPositions) =>
        incorrectPositions.LongCount(row => row.Any(incorrect => incorrect));

    private static void WriteValidationResult(
        TrainConfig config,
        bool remembered,
        long incorrect,
        long epoch) {
        var mode = config.TrainUntilRemembered
            ? $"remembered={remembered.ToString().ToLowerInvariant()}"
            : "only-train-incorrect=true";
        Console.WriteLine($"{mode} incorrect={incorrect} epoch={epoch}");
    }

    internal static void AverageAccumulatedGradients(
        IEnumerable<Parameter> parameters, int accumulated) {
        if (accumulated <= 0)
            throw new ArgumentOutOfRangeException(nameof(accumulated));
        // The last group in an epoch can contain fewer micro batches.
        using var noGrad = torch.no_grad();
        foreach (var parameter in parameters) {
            using var gradient = parameter.grad;
            gradient?.mul_(1d / accumulated);
        }
    }

    private static ScalarType ResolveDType(string name) => name switch {
        "float32" => ScalarType.Float32,
        "float16" => ScalarType.Float16,
        "bfloat16" => ScalarType.BFloat16,
        _ => throw new ArgumentException($"unknown dtype: {name}")
    };

    private static double ScheduledLearningRate(TrainConfig config, long step) {
        if (step < config.WarmupSteps && config.WarmupSteps > 0)
            return config.LearningRate * (step + 1d) / config.WarmupSteps;
        return config.LearningRate;
    }

    private static void WriteTrainingState(string outputDirectory, long step, double loss, double learningRate) {
        Directory.CreateDirectory(outputDirectory);
        var state = new { step, loss, learning_rate = learningRate };
        File.WriteAllText(
            Path.Combine(outputDirectory, "training_state.json"),
            JsonSerializer.Serialize(state, new JsonSerializerOptions { WriteIndented = true }) + Environment.NewLine);
    }

    private static void Shuffle<T>(T[] values, Random random) {
        for (var index = values.Length - 1; index > 0; --index) {
            var other = random.Next(index + 1);
            (values[index], values[other]) = (values[other], values[index]);
        }
    }
}
