using System.Globalization;
using System.Text.Json;
using TorchSharp;
using static TorchSharp.torch;

namespace Llavon.Lora;

public sealed record TrainingSample(
    long[] Tokens,
    long[] Labels,
    float[] LossWeights,
    bool[] AttentionMask,
    IReadOnlyList<long[]?> CandidateMasks);

public readonly record struct SamplePlacement(int Row, int Offset, int Length);

public sealed class TrainingBatch : IDisposable {
    public required Tensor Tokens { get; init; }
    public required Tensor Labels { get; init; }
    public required Tensor LossWeights { get; init; }
    public required Tensor AttentionMask { get; init; }
    public required IReadOnlyList<IReadOnlyList<long[]?>> CandidateMasks { get; init; }
    public required IReadOnlyList<SamplePlacement> Placements { get; init; }

    public SequenceLayout Layout(Device device) {
        var rows = Tokens.shape[0];
        var sequence = Tokens.shape[1];
        var attention = AttentionMask.cpu().data<bool>().ToArray();
        var positions = new long[rows, sequence];
        var documents = new long[rows, sequence];
        for (var row = 0; row < rows; ++row)
            for (var position = 0; position < sequence; ++position)
                documents[row, position] = -1;
        var documentsInRow = new int[rows];
        foreach (var placement in Placements) {
            var document = documentsInRow[placement.Row]++;
            long position = -1;
            for (var offset = 0; offset < placement.Length; ++offset) {
                var column = placement.Offset + offset;
                if (attention[placement.Row * sequence + column])
                    ++position;
                positions[placement.Row, column] = Math.Max(position, 0);
                documents[placement.Row, column] = document;
            }
        }
        return new SequenceLayout(
            AttentionMask.to(device),
            torch.tensor(positions, dtype: ScalarType.Int64, device: device),
            torch.tensor(documents, dtype: ScalarType.Int64, device: device));
    }

    public void Dispose() {
        Tokens.Dispose();
        Labels.Dispose();
        LossWeights.Dispose();
        AttentionMask.Dispose();
    }
}

public static class Dataset {
    public static int CountConflictingTargets(IReadOnlyList<TrainingSample> samples) {
        var targets = new Dictionary<string, long>(StringComparer.Ordinal);
        var conflicts = new HashSet<string>(StringComparer.Ordinal);
        foreach (var sample in samples) {
            for (var position = 1; position < sample.Tokens.Length; ++position) {
                if (!sample.AttentionMask[position] || sample.Labels[position] == -100 ||
                    sample.LossWeights[position] <= 0)
                    continue;

                // A causal model sees exactly this token prefix when predicting
                // the label at position. Different labels for the same prefix
                // cannot both be remembered.
                var key = string.Join(',', sample.Tokens.Take(position));
                if (targets.TryGetValue(key, out var target)) {
                    if (target != sample.Labels[position])
                        conflicts.Add(key);
                } else {
                    targets.Add(key, sample.Labels[position]);
                }
            }
        }
        return conflicts.Count;
    }

    public static IReadOnlyList<TrainingSample> LoadJsonLines(
        string path,
        long vocabularySize,
        long maximumSequenceLength,
        bool useCandidateMasks = true) {
        var samples = new List<TrainingSample>();
        using var reader = new StreamReader(path);
        var lineNumber = 0;
        while (reader.ReadLine() is { } line) {
            ++lineNumber;
            if (string.IsNullOrWhiteSpace(line))
                continue;

            try {
                using var document = JsonDocument.Parse(line);
                samples.Add(ParseSample(
                    document.RootElement, lineNumber, vocabularySize, maximumSequenceLength, useCandidateMasks));
            } catch (JsonException exception) {
                throw new InvalidDataException($"invalid JSON on line {lineNumber}: {exception.Message}", exception);
            }
        }

        return samples.Count > 0
            ? samples
            : throw new InvalidDataException($"training data contains no samples: {path}");
    }

    public static TrainingBatch MakeBatch(
        IReadOnlyList<TrainingSample> samples,
        IReadOnlyList<int> indices,
        long padTokenId,
        IReadOnlyList<bool[]>? includedLossPositions = null) {
        if (indices.Count == 0)
            throw new ArgumentException("cannot create an empty batch", nameof(indices));
        var placements = indices
            .Select((index, row) => new SamplePlacement(row, 0, samples[index].Tokens.Length))
            .ToArray();
        return Assemble(samples, indices, placements, padTokenId, includedLossPositions);
    }

    public static TrainingBatch MakePackedBatch(
        IReadOnlyList<TrainingSample> samples,
        IReadOnlyList<int> indices,
        long padTokenId,
        long rowCapacity,
        IReadOnlyList<bool[]>? includedLossPositions = null) {
        if (indices.Count == 0)
            throw new ArgumentException("cannot create an empty batch", nameof(indices));
        var rowLengths = new List<int>();
        var placements = new SamplePlacement[indices.Count];
        for (var order = 0; order < indices.Count; ++order) {
            var length = samples[indices[order]].Tokens.Length;
            if (length > rowCapacity)
                throw new ArgumentException("sample is longer than the row capacity", nameof(rowCapacity));
            var row = rowLengths.FindIndex(used => used + length <= rowCapacity);
            if (row < 0) {
                row = rowLengths.Count;
                rowLengths.Add(0);
            }
            placements[order] = new SamplePlacement(row, rowLengths[row], length);
            rowLengths[row] += length;
        }
        return Assemble(samples, indices, placements, padTokenId, includedLossPositions);
    }

    private static TrainingBatch Assemble(
        IReadOnlyList<TrainingSample> samples,
        IReadOnlyList<int> indices,
        IReadOnlyList<SamplePlacement> placements,
        long padTokenId,
        IReadOnlyList<bool[]>? includedLossPositions) {
        if (includedLossPositions is not null && includedLossPositions.Count != samples.Count)
            throw new ArgumentException(
                "loss position masks must match the sample count", nameof(includedLossPositions));

        var rows = placements.Max(placement => placement.Row) + 1;
        var sequenceLength = placements.Max(placement => placement.Offset + placement.Length);
        var tokens = new long[rows, sequenceLength];
        var labels = new long[rows, sequenceLength];
        var weights = new float[rows, sequenceLength];
        var attention = new bool[rows, sequenceLength];
        var masks = Enumerable.Range(0, rows).Select(_ => new long[]?[sequenceLength]).ToArray();
        for (var row = 0; row < rows; ++row) {
            for (var position = 0; position < sequenceLength; ++position) {
                tokens[row, position] = padTokenId;
                labels[row, position] = -100;
            }
        }

        for (var order = 0; order < indices.Count; ++order) {
            var sampleIndex = indices[order];
            var sample = samples[sampleIndex];
            var (row, offset, _) = placements[order];
            var includedPositions = includedLossPositions?[sampleIndex];
            if (includedPositions is not null && includedPositions.Length != sample.Tokens.Length)
                throw new ArgumentException(
                    "loss position mask must match the sample token count",
                    nameof(includedLossPositions));
            for (var position = 0; position < sample.Tokens.Length; ++position) {
                var column = offset + position;
                tokens[row, column] = sample.Tokens[position];
                attention[row, column] = sample.AttentionMask[position];
                if (position == 0)
                    continue;
                labels[row, column] = sample.Labels[position];
                weights[row, column] = includedPositions is null || includedPositions[position]
                    ? sample.LossWeights[position]
                    : 0;
                masks[row][column] = sample.CandidateMasks[position];
            }
        }

        return new TrainingBatch {
            Tokens = torch.tensor(tokens, dtype: ScalarType.Int64),
            Labels = torch.tensor(labels, dtype: ScalarType.Int64),
            LossWeights = torch.tensor(weights, dtype: ScalarType.Float32),
            AttentionMask = torch.tensor(attention, dtype: ScalarType.Bool),
            CandidateMasks = masks,
            Placements = placements
        };
    }

    private static TrainingSample ParseSample(
        JsonElement row,
        int lineNumber,
        long vocabularySize,
        long maximumSequenceLength,
        bool useCandidateMasks) {
        var tokens = row.TryGetProperty("tokens", out var tokensElement)
            ? ReadLongArray(tokensElement, lineNumber, "tokens")
            : row.TryGetProperty("input_ids", out tokensElement)
                ? ReadLongArray(tokensElement, lineNumber, "input_ids")
                : throw Error(lineNumber, "is missing 'tokens' (or 'input_ids')");

        if (tokens.Length < 2 || tokens.LongLength > maximumSequenceLength)
            throw Error(lineNumber, "token count must be in [2, max-seq-length]");

        var labels = row.TryGetProperty("labels", out var labelsElement)
            ? ReadLongArray(labelsElement, lineNumber, "labels")
            : [.. tokens];
        RequireLength(labels.Length, tokens.Length, lineNumber, "labels");

        JsonElement weightsElement;
        if (!row.TryGetProperty("loss_weights", out weightsElement) &&
            !row.TryGetProperty("loss_mask", out weightsElement))
            throw Error(lineNumber, "is missing 'loss_weights' (or 'loss_mask')");
        var weights = ReadFloatArray(weightsElement, lineNumber, "loss_weights");
        RequireLength(weights.Length, tokens.Length, lineNumber, "loss_weights");

        var attention = row.TryGetProperty("attention_mask", out var attentionElement)
            ? ReadAttentionMask(attentionElement, lineNumber)
            : Enumerable.Repeat(true, tokens.Length).ToArray();
        RequireLength(attention.Length, tokens.Length, lineNumber, "attention_mask");

        var candidateMasks = new long[]?[tokens.Length];
        if (useCandidateMasks && row.TryGetProperty("candidate_masks", out var masksElement)) {
            if (masksElement.ValueKind != JsonValueKind.Array)
                throw Error(lineNumber, "'candidate_masks' must be an array");
            RequireLength(masksElement.GetArrayLength(), tokens.Length, lineNumber, "candidate_masks");
            var position = 0;
            foreach (var maskElement in masksElement.EnumerateArray()) {
                if (maskElement.ValueKind == JsonValueKind.Null) {
                    ++position;
                    continue;
                }
                var candidates = ReadLongArray(maskElement, lineNumber, $"candidate_masks[{position}]")
                    .Distinct()
                    .Order()
                    .ToArray();
                if (candidates.Length == 0)
                    throw Error(lineNumber, $"candidate mask at position {position} must be null or non-empty");
                if (candidates.Any(token => token < 0 || token >= vocabularySize))
                    throw Error(lineNumber, "candidate token is outside vocabulary");
                candidateMasks[position++] = candidates;
            }
        }

        var hasLoss = false;
        for (var position = 0; position < tokens.Length; ++position) {
            if (tokens[position] < 0 || tokens[position] >= vocabularySize ||
                labels[position] != -100 && (labels[position] < 0 || labels[position] >= vocabularySize))
                throw Error(lineNumber, "token or label is outside vocabulary");
            if (!float.IsFinite(weights[position]) || weights[position] < 0)
                throw Error(lineNumber, "loss weights must be finite and non-negative");
            if (position > 0 && attention[position] && labels[position] != -100 && weights[position] > 0) {
                if (candidateMasks[position] is { } candidates &&
                    Array.BinarySearch(candidates, labels[position]) < 0)
                    throw Error(
                        lineNumber,
                        $"target label {labels[position]} at position {position} is missing from its candidate mask");
                hasLoss = true;
            }
        }

        return hasLoss
            ? new TrainingSample(tokens, labels, weights, attention, candidateMasks)
            : throw Error(lineNumber, "has no trainable position");
    }

    private static long[] ReadLongArray(JsonElement element, int line, string name) {
        if (element.ValueKind != JsonValueKind.Array)
            throw Error(line, $"'{name}' must be an array");
        return element.EnumerateArray().Select(value => value.GetInt64()).ToArray();
    }

    private static float[] ReadFloatArray(JsonElement element, int line, string name) {
        if (element.ValueKind != JsonValueKind.Array)
            throw Error(line, $"'{name}' must be an array");
        return element.EnumerateArray().Select(value => value.GetSingle()).ToArray();
    }

    private static bool[] ReadAttentionMask(JsonElement element, int line) {
        var values = ReadLongArray(element, line, "attention_mask");
        if (values.Any(value => value is not (0 or 1)))
            throw Error(line, "attention_mask values must be 0 or 1");
        return values.Select(value => value == 1).ToArray();
    }

    private static void RequireLength(int actual, int expected, int line, string name) {
        if (actual != expected)
            throw Error(line, $"'{name}' length {actual.ToString(CultureInfo.InvariantCulture)} " +
                              $"does not match tokens length {expected.ToString(CultureInfo.InvariantCulture)}");
    }

    private static InvalidDataException Error(int line, string message) =>
        new($"line {line.ToString(CultureInfo.InvariantCulture)}: {message}");
}
