using Llavon.Lora;
using Llavon.Lora.Integration;
using System.Diagnostics;
using System.Text.Json;
using TorchSharp;
using Xunit;
using static TorchSharp.torch;

namespace Llavon.Lora.Tests;

public sealed class TrainerTests {
    [Fact]
    public void ImeRuntimeTablesMatchImeCoreTokenizationRules() {
        var root = Path.Combine(Path.GetTempPath(), $"llavon-ime-tables-{Guid.NewGuid():N}");
        var tokenDirectory = Path.Combine(root, "tokens");
        Directory.CreateDirectory(tokenDirectory);
        try {
            File.WriteAllText(Path.Combine(tokenDirectory, "chars.json"),
                """{"你":9,"妳":10,"好":11}""");
            File.WriteAllText(Path.Combine(tokenDirectory, "latin.json"),
                """{"python":12}""");
            File.WriteAllText(Path.Combine(tokenDirectory, "special_tokens.json"),
                """{"<PAD>":0,"<BOS>":1,"<EOS>":2,"<SEP>":3,"<UNK>":4,"<SP>":5,"<LATIN>":6}""");
            File.WriteAllText(Path.Combine(tokenDirectory, "bpmf.json"),
                """{"<ㄋㄧˇ>":13}""");
            File.WriteAllText(Path.Combine(root, "bopomofo_char.json"),
                """{"ㄋㄧˇ":["你","妳"]}""");
            var vocabularyPath = Path.Combine(root, "ime_vocab.json");
            File.WriteAllText(vocabularyPath,
                """{"tokens":["<PAD>","<BOS>","<EOS>","<SEP>","<UNK>","<SP>","<LATIN>","x","y","你","妳","好","<LATIN:python>","<ㄋㄧˇ>"]}""");

            var tables = ImeRuntimeTables.Load(root);

            tables.ValidateVocabulary(vocabularyPath, 14);
            Assert.Equal([1L, 12L, 5L, 11L, 13L, 3L], tables.TokenizePrompt("??Python 好", ["ㄋㄧˇ"]));
            Assert.Equal([(9L, "你"), (10L, "妳")], tables.CandidateTokens("ㄋㄧˇ"));
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void DatasetLoadsAliasesAndCandidateMasks() {
        var path = TemporaryPath(".jsonl");
        try {
            File.WriteAllText(path,
                """
                {"input_ids":[1,4,3,7,2],"labels":[-100,-100,-100,7,2],"loss_mask":[0,0,0,1,1],"candidate_masks":[null,null,null,[8,7,7],null]}
                """);
            var samples = Dataset.LoadJsonLines(path, 10, 8);
            Assert.Single(samples);
            Assert.Equal([7L, 8L], samples[0].CandidateMasks[3]!);
            using var batch = Dataset.MakeBatch(samples, [0], 0);
            Assert.Equal([1L, 5L], batch.Tokens.shape);
        } finally {
            File.Delete(path);
        }
    }

    [Fact]
    public void DisabledCandidateMasksUseFullVocabularyLossAndValidation() {
        var path = TemporaryPath(".jsonl");
        try {
            File.WriteAllText(path,
                """
                {"tokens":[0,1,2,0,3,2],"labels":[-100,1,2,-100,3,2],"loss_weights":[1,1,3,9,0,2],"attention_mask":[1,1,1,1,1,0],"candidate_masks":[null,[1,2],[1,2],null,[3],[2]]}
                {"tokens":[0,3],"loss_weights":[0,2],"candidate_masks":[null,[3]]}
                """);
            var samples = Dataset.LoadJsonLines(path, 4, 8, useCandidateMasks: false);
            Assert.All(samples, sample => Assert.All(sample.CandidateMasks, mask => Assert.Null(mask)));
            using var batch = Dataset.MakeBatch(samples, [0, 1], 0);
            using var logits = torch.zeros(2, 6, 4, dtype: ScalarType.Float32);
            // A token outside every candidate list wins the full-vocabulary argmax.
            logits[0, 0, 0] = 2;
            logits[0, 1, 0] = 2;
            logits[1, 0, 0] = 2;
            logits.requires_grad_();
            using var scope = torch.NewDisposeScope();
            var expected = torch.nn.functional.cross_entropy(
                torch.stack(new[] { logits[0, 0], logits[0, 1], logits[1, 0] }),
                torch.tensor(new long[] { 1, 2, 3 }),
                reduction: torch.nn.Reduction.None);
            var expectedWeighted = (expected * torch.tensor(new float[] { 1, 3, 2 })).sum() / 6;

            var loss = Trainer.CandidateConstrainedLoss(logits, batch);
            Assert.Equal(expectedWeighted.item<float>(), loss.item<float>(), 5);
            Assert.Equal(3, Trainer.CountIncorrectPredictions(logits, batch));
            var incorrect = Trainer.FindIncorrectPredictionPositions(logits, batch);
            Assert.Equal(new[] { false, true, true, false, false, false }, incorrect[0]);
            Assert.Equal(new[] { false, true }, incorrect[1]);

            loss.backward();
            using var gradient = logits.grad;
            Assert.NotNull(gradient);
            Assert.True(gradient[0, 0, 0].item<float>() > 0);
            Assert.Equal(0f, gradient[0, 2..6].abs().sum().item<float>());
            Assert.Equal(0f, gradient[1, 1..6].abs().sum().item<float>());
        } finally {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("[null,[2]]")]
    [InlineData("[null,[99]]")]
    [InlineData("[null,[]]")]
    [InlineData("[]")]
    [InlineData("false")]
    public void DisabledCandidateMasksSkipCandidateValidation(string masks) {
        var path = TemporaryPath(".jsonl");
        try {
            File.WriteAllText(path,
                "{\"tokens\":[0,1],\"loss_weights\":[0,1],\"candidate_masks\":" + masks + "}");
            Assert.Throws<InvalidDataException>(() => Dataset.LoadJsonLines(path, 4, 8));
            var samples = Dataset.LoadJsonLines(path, 4, 8, useCandidateMasks: false);
            Assert.All(Assert.Single(samples).CandidateMasks, mask => Assert.Null(mask));
        } finally {
            File.Delete(path);
        }
    }

    [Fact]
    public void DatasetRejectsInvalidFirstToken() {
        var path = TemporaryPath(".jsonl");
        try {
            File.WriteAllText(path,
                """
                {"tokens":[99,2],"labels":[-100,2],"loss_weights":[0,1]}
                """);
            Assert.Throws<InvalidDataException>(() => Dataset.LoadJsonLines(path, 10, 8));
        } finally {
            File.Delete(path);
        }
    }

    [Fact]
    public void CandidateConstrainedLossUsesOnlyProvidedTokens() {
        using var batch = new TrainingBatch {
            Tokens = torch.tensor(new long[,] { { 0, 0 } }),
            Labels = torch.tensor(new long[,] { { -100, 1 } }),
            LossWeights = torch.tensor(new float[,] { { 0, 1 } }),
            AttentionMask = torch.tensor(new bool[,] { { true, true } }),
            CandidateMasks = new List<IReadOnlyList<long[]?>> { new long[]?[] { null, [1, 2] } },
            Placements = [new(0, 0, 2)]
        };
        using var logits = torch.zeros(1, 2, 4, dtype: ScalarType.Float32);
        logits[0, 0, 1] = 2;
        logits[0, 0, 2] = 1;
        using var loss = Trainer.CandidateConstrainedLoss(logits, batch);
        Assert.Equal(0.3132617, loss.item<float>(), 5);
    }

    [Fact]
    public void RememberedCheckUsesCandidateConstrainedArgmax() {
        using var batch = new TrainingBatch {
            Tokens = torch.tensor(new long[,] { { 0, 1, 2 } }),
            Labels = torch.tensor(new long[,] { { -100, 1, 2 } }),
            LossWeights = torch.tensor(new float[,] { { 0, 1, 1 } }),
            AttentionMask = torch.tensor(new bool[,] { { true, true, true } }),
            CandidateMasks = new List<IReadOnlyList<long[]?>> {
                new long[]?[] { null, [1, 3], [2, 4] }
            },
            Placements = [new(0, 0, 3)]
        };
        using var logits = torch.zeros(1, 3, 5, dtype: ScalarType.Float32);
        logits[0, 0, 1] = 2;
        logits[0, 0, 3] = 1;
        logits[0, 1, 2] = 1;
        logits[0, 1, 4] = 2;

        Assert.Equal(1, Trainer.CountIncorrectPredictions(logits, batch));
        logits[0, 1, 2] = 3;
        Assert.Equal(0, Trainer.CountIncorrectPredictions(logits, batch));
    }

    [Fact]
    public void RememberedSamplesAreSkippedUntilValidationFails() {
        using var batch = new TrainingBatch {
            Tokens = torch.tensor(new long[,] { { 0, 1 }, { 0, 2 } }),
            Labels = torch.tensor(new long[,] { { -100, 1 }, { -100, 2 } }),
            LossWeights = torch.tensor(new float[,] { { 0, 1 }, { 0, 1 } }),
            AttentionMask = torch.tensor(new bool[,] { { true, true }, { true, true } }),
            CandidateMasks = new List<IReadOnlyList<long[]?>> {
                new long[]?[] { null, [1, 3] },
                new long[]?[] { null, [2, 4] }
            },
            Placements = [new(0, 0, 2), new(1, 0, 2)]
        };
        using var logits = torch.zeros(2, 2, 5, dtype: ScalarType.Float32);
        logits[0, 0, 1] = 2;
        logits[0, 0, 3] = 1;
        logits[1, 0, 2] = 1;
        logits[1, 0, 4] = 2;

        var incorrect = Trainer.FindIncorrectPredictionPositions(logits, batch);
        Assert.Equal([1], Trainer.SelectSamplesForTraining([0, 1], incorrect));

        logits[0, 0, 3] = 3;
        incorrect = Trainer.FindIncorrectPredictionPositions(logits, batch);
        Assert.Equal([0, 1], Trainer.SelectSamplesForTraining([0, 1], incorrect));
    }

    [Fact]
    public void IncorrectOnlyMaskExcludesCorrectTargetsWithinFailedSample() {
        var samples = new[] {
            new TrainingSample(
                [0, 1, 2],
                [-100, 1, 2],
                [0, 1, 1],
                [true, true, true],
                new long[]?[] { null, [1, 3], [2, 4] })
        };
        using var validationBatch = Dataset.MakeBatch(samples, [0], 0);
        using var logits = torch.zeros(1, 3, 5, dtype: ScalarType.Float32);
        logits[0, 0, 1] = 2;
        logits[0, 0, 3] = 1;
        logits[0, 1, 2] = 1;
        logits[0, 1, 4] = 2;
        var incorrect = Trainer.FindIncorrectPredictionPositions(logits, validationBatch);

        using var fullSampleBatch = Dataset.MakeBatch(samples, [0], 0);
        using var incorrectOnlyBatch = Dataset.MakeBatch(samples, [0], 0, incorrect);

        Assert.Equal(1f, fullSampleBatch.LossWeights[0, 1].item<float>());
        Assert.Equal(1f, fullSampleBatch.LossWeights[0, 2].item<float>());
        Assert.Equal(0f, incorrectOnlyBatch.LossWeights[0, 1].item<float>());
        Assert.Equal(1f, incorrectOnlyBatch.LossWeights[0, 2].item<float>());
    }

    [Theory]
    [InlineData(false, false, false, false, false)]
    [InlineData(true, false, true, true, false)]
    [InlineData(false, true, true, false, true)]
    [InlineData(true, true, true, true, true)]
    public void TrainingModesRemainIndependent(
        bool trainUntilRemembered,
        bool onlyTrainIncorrect,
        bool validates,
        bool repeats,
        bool masksCorrectPositions) {
        var mode = Trainer.ResolveTrainingMode(trainUntilRemembered, onlyTrainIncorrect);

        Assert.Equal(validates, mode.ValidatesEveryEpoch);
        Assert.Equal(repeats, mode.RepeatsUntilRemembered);
        Assert.Equal(masksCorrectPositions, mode.MasksCorrectPositions);
        Assert.Equal(repeats, mode.ShouldContinue(epoch: 3, epochs: 3, remembered: false));
        Assert.Equal(!repeats, mode.ShouldContinue(epoch: 0, epochs: 3, remembered: true));
    }

    [Fact]
    public void ConflictCheckOnlyReportsDifferentTargetsForTheSameInput() {
        static TrainingSample Sample(long[] tokens) => new(
            tokens,
            [-100, -100, tokens[2]],
            [0, 0, 1],
            [true, true, true],
            new long[]?[] { null, null, [3, 4] });

        Assert.Equal(0, Dataset.CountConflictingTargets([
            Sample([1, 2, 3]),
            Sample([1, 2, 3]),
            Sample([1, 5, 4])
        ]));
        Assert.Equal(1, Dataset.CountConflictingTargets([
            Sample([1, 2, 3]),
            Sample([1, 2, 4])
        ]));
    }

    [Fact]
    public void GradientAccumulationAveragesTheActualTailSize() {
        using var parameter = torch.nn.Parameter(torch.tensor(2f));
        using var loss = parameter * 3;
        loss.backward();

        Trainer.AverageAccumulatedGradients([parameter], 2);

        using var gradient = parameter.grad;
        Assert.NotNull(gradient);
        Assert.Equal(1.5f, gradient.item<float>(), 5);
    }

    [Fact]
    public void CandidateConstrainedLossBatchesDifferentCandidateWidthsAndFullVocabularyRows() {
        using var batch = new TrainingBatch {
            Tokens = torch.tensor(new long[,] { { 0, 0, 0 }, { 0, 0, 0 } }),
            Labels = torch.tensor(new long[,] { { -100, 1, 3 }, { -100, 2, -100 } }),
            LossWeights = torch.tensor(new float[,] { { 0, 1, 2 }, { 0, 3, 0 } }),
            AttentionMask = torch.tensor(new bool[,] { { true, true, true }, { true, true, false } }),
            CandidateMasks = new List<IReadOnlyList<long[]?>> {
                new long[]?[] { null, [1, 2], null },
                new long[]?[] { null, [0, 2, 3], [0] }
            },
            Placements = [new(0, 0, 3), new(1, 0, 3)]
        };
        using var logits = torch.zeros(2, 3, 4, dtype: ScalarType.Float32);
        logits[0, 0, 1] = 2;
        logits[0, 0, 2] = 1;
        logits[1, 0, 2] = 1;

        using var loss = Trainer.CandidateConstrainedLoss(logits, batch);

        var expected = (0.3132616875 + 2 * Math.Log(4) + 3 * (Math.Log(Math.E + 2) - 1)) / 6;
        Assert.Equal(expected, loss.item<float>(), 5);
    }

    [Fact]
    public void DatasetRejectsCandidateMaskWithoutTarget() {
        var path = TemporaryPath(".jsonl");
        try {
            File.WriteAllText(path,
                """
                {"tokens":[0,0],"labels":[-100,1],"loss_weights":[0,1],"candidate_masks":[null,[2]]}
                """);
            var error = Assert.Throws<InvalidDataException>(() => Dataset.LoadJsonLines(path, 4, 8));
            Assert.Contains("target label 1 at position 1", error.Message);
        } finally {
            File.Delete(path);
        }
    }

    [Fact]
    public void TrainingRejectsFloat16WithoutMasterWeights() {
        var config = new TrainConfig {
            ModelConfigPath = "config.json",
            ModelPath = "model.safetensors",
            TrainDataPath = "training.jsonl",
            OutputDirectory = "adapter",
            TargetModules = new HashSet<string> { "q_proj" },
            PadTokenId = 0,
            MaxSequenceLength = 8,
            DType = "float16"
        };
        var model = new ModelConfig(10, 8, 16, 1, 2, 2, 4, 8, 1e-5, 10000, false, false, false, "silu");

        var error = Assert.Throws<ArgumentException>(() => config.Validate(model));

        Assert.Contains("master weights", error.Message);
    }

    [Fact]
    public void SafeTensorsRoundTrips() {
        var path = TemporaryPath(".safetensors");
        using var source = torch.arange(6, dtype: ScalarType.Float32).view(2, 3);
        try {
            SafeTensors.Save(path, new Dictionary<string, Tensor> { ["weight"] = source });
            var loaded = SafeTensors.LoadModel(path);
            try {
                Assert.True(loaded.ContainsKey("weight"));
                Assert.True(torch.allclose(source, loaded["weight"]));
            } finally {
                foreach (var tensor in loaded.Values)
                    tensor.Dispose();
            }
        } finally {
            File.Delete(path);
        }
    }

    [Fact]
    public void SafeTensorsCanLoadOnlyRequestedWeights() {
        var path = TemporaryPath(".safetensors");
        using var wanted = torch.ones(2, 2);
        using var ignored = torch.zeros(3, 3);
        try {
            SafeTensors.Save(path, new Dictionary<string, Tensor> {
                ["wanted.weight"] = wanted,
                ["ignored.weight"] = ignored
            });

            var loaded = SafeTensors.LoadModel(
                path,
                new HashSet<string>(StringComparer.Ordinal) { "wanted.weight" });
            try {
                Assert.Single(loaded);
                Assert.Contains("wanted.weight", loaded);
            } finally {
                foreach (var tensor in loaded.Values)
                    tensor.Dispose();
            }
        } finally {
            File.Delete(path);
        }
    }

    [Fact]
    public void SpectralAnalysisFindsAHighRankingIntruderDimension() {
        using var singularValues = torch.arange(8, 0, -1, dtype: ScalarType.Float32);
        using var baseWeight = torch.diag(singularValues);
        using var direction = torch.ones(8, dtype: ScalarType.Float32) / Math.Sqrt(8);
        using var adapterA = direction.unsqueeze(0) * 10;
        using var adapterB = direction.unsqueeze(1) * 10;

        var result = SpectralAnalyzer.AnalyzeMatrix(
            "projection.weight", baseWeight, adapterA, adapterB, 1, 1, 0.5);

        var intruder = Assert.Single(result.IntruderDimensions);
        Assert.Equal(1, intruder.Rank);
        Assert.True(intruder.MaxAbsoluteCosineSimilarity < 0.5);
        Assert.True(intruder.SingularValue > 100);
    }

    [Fact]
    public void SpectralAnalysisDoesNotMisclassifyAnUnchangedWeight() {
        using var singularValues = torch.arange(8, 0, -1, dtype: ScalarType.Float32);
        using var baseWeight = torch.diag(singularValues);
        using var adapterA = torch.ones(1, 8);
        using var adapterB = torch.zeros(8, 1);

        var result = SpectralAnalyzer.AnalyzeMatrix(
            "projection.weight", baseWeight, adapterA, adapterB, 1, 3, 0.5);

        Assert.Empty(result.IntruderDimensions);
        Assert.All(result.MaxAbsoluteCosineSimilarities, similarity => Assert.True(similarity > 0.999));
    }

    [Fact]
    public void StabilizationScalesTheTopIntruderAndRemainsALowRankAdapter() {
        using var singularValues = torch.arange(8, 0, -1, dtype: ScalarType.Float32);
        using var baseWeight = torch.diag(singularValues);
        using var direction = torch.ones(8, dtype: ScalarType.Float32) / Math.Sqrt(8);
        using var adapterA = direction.unsqueeze(0) * 10;
        using var adapterB = direction.unsqueeze(1) * 10;
        using var original = baseWeight + torch.matmul(adapterB, adapterA);
        var (u, values, vh) = torch.linalg.svd(original, fullMatrices: false);
        using (u)
        using (values)
        using (vh)
        using (var topComponent = torch.matmul(u.narrow(1, 0, 1), vh.narrow(0, 0, 1)) * values[0])
        using (var expected = original - topComponent * 0.5)
        using (var stabilized = SpectralAnalyzer.StabilizeMatrix(
                   "projection.weight", baseWeight, adapterA, adapterB, 1, 1, 0.5, 0.5))
        using (var actual = baseWeight + torch.matmul(stabilized.AdapterB, stabilized.AdapterA)) {
            Assert.Equal([2L, 8L], stabilized.AdapterA.shape);
            Assert.Equal([8L, 2L], stabilized.AdapterB.shape);
            Assert.True(torch.allclose(expected, actual, rtol: 1e-5, atol: 1e-5));
        }
    }

    [Fact]
    public void StabilizationWritesADirectlyUsablePeftAdapter() {
        var root = Path.Combine(Path.GetTempPath(), $"llavon-stabilize-{Guid.NewGuid():N}");
        var modelPath = Path.Combine(root, "model.safetensors");
        var adapterDirectory = Path.Combine(root, "adapter");
        var outputDirectory = Path.Combine(root, "stabilized");
        Directory.CreateDirectory(adapterDirectory);
        using var singularValues = torch.arange(8, 0, -1, dtype: ScalarType.Float32);
        using var baseWeight = torch.diag(singularValues);
        using var direction = torch.ones(8, dtype: ScalarType.Float32) / Math.Sqrt(8);
        using var adapterA = direction.unsqueeze(0) * 10;
        using var adapterB = direction.unsqueeze(1) * 10;
        try {
            SafeTensors.Save(modelPath, new Dictionary<string, Tensor> {
                ["projection.weight"] = baseWeight
            });
            SafeTensors.Save(
                Path.Combine(adapterDirectory, "adapter_model.safetensors"),
                new Dictionary<string, Tensor> {
                    ["base_model.model.projection.lora_A.weight"] = adapterA,
                    ["base_model.model.projection.lora_B.weight"] = adapterB
                });
            File.WriteAllText(
                Path.Combine(adapterDirectory, "adapter_config.json"),
                """
                {"base_model_name_or_path":"model","bias":"none","fan_in_fan_out":false,"inference_mode":true,"lora_alpha":1,"lora_dropout":0,"peft_type":"LORA","r":1,"target_modules":["projection"],"task_type":"CAUSAL_LM"}
                """);
            File.WriteAllText(
                Path.Combine(adapterDirectory, "training_state.json"),
                """{"step":7,"loss":0.25,"learning_rate":0.0001}""");

            var result = SpectralAnalyzer.Stabilize(new SpectralStabilizationConfig {
                ModelPath = modelPath,
                AdapterDirectory = adapterDirectory,
                OutputDirectory = outputDirectory,
                TopK = 1,
                SimilarityThreshold = 0.5,
                IntruderScale = 0.9
            });

            Assert.Equal(1, result.ScaledIntruderCount);
            Assert.Equal(2, result.StabilizedRank);
            var config = AdapterConfig.Load(outputDirectory);
            Assert.Equal(2, config.Rank);
            Assert.Equal(2, config.Alpha);
            Assert.True(File.Exists(Path.Combine(outputDirectory, "stabilization_state.json")));
            Assert.True(File.Exists(Path.Combine(outputDirectory, "training_state.json")));
            var tensors = SafeTensors.LoadModel(Path.Combine(outputDirectory, "adapter_model.safetensors"));
            try {
                Assert.Equal([2L, 8L], tensors["base_model.model.projection.lora_A.weight"].shape);
                Assert.Equal([8L, 2L], tensors["base_model.model.projection.lora_B.weight"].shape);
            } finally {
                foreach (var tensor in tensors.Values)
                    tensor.Dispose();
            }
        } finally {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TinyLlamaTrainsAndWritesPeftAdapter(bool useCandidateLoss) {
        var root = Path.Combine(Path.GetTempPath(), $"llavon-lora-{Guid.NewGuid():N}");
        var modelDirectory = Path.Combine(root, "model");
        var outputDirectory = Path.Combine(root, "adapter");
        var resumedOutputDirectory = Path.Combine(root, "adapter-resumed");
        var tailOutputDirectory = Path.Combine(root, "adapter-tail");
        Directory.CreateDirectory(modelDirectory);
        var weights = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        try {
            torch.manual_seed(7);
            weights.Add("model.embed_tokens.weight", torch.randn(8, 4) * 0.02);
            weights.Add("model.layers.0.input_layernorm.weight", torch.ones(4));
            weights.Add("model.layers.0.post_attention_layernorm.weight", torch.ones(4));
            weights.Add("model.layers.0.self_attn.q_proj.weight", torch.randn(4, 4) * 0.02);
            weights.Add("model.layers.0.self_attn.k_proj.weight", torch.randn(2, 4) * 0.02);
            weights.Add("model.layers.0.self_attn.v_proj.weight", torch.randn(2, 4) * 0.02);
            weights.Add("model.layers.0.self_attn.o_proj.weight", torch.randn(4, 4) * 0.02);
            weights.Add("model.layers.0.mlp.gate_proj.weight", torch.randn(8, 4) * 0.02);
            weights.Add("model.layers.0.mlp.up_proj.weight", torch.randn(8, 4) * 0.02);
            weights.Add("model.layers.0.mlp.down_proj.weight", torch.randn(4, 8) * 0.02);
            weights.Add("model.norm.weight", torch.ones(4));
            weights.Add("lm_head.weight", torch.randn(8, 4) * 0.02);
            SafeTensors.Save(Path.Combine(modelDirectory, "model.safetensors"), weights);

            var modelConfigPath = Path.Combine(modelDirectory, "config.json");
            File.WriteAllText(modelConfigPath, JsonSerializer.Serialize(new {
                model_type = "llama",
                vocab_size = 8,
                hidden_size = 4,
                intermediate_size = 8,
                num_hidden_layers = 1,
                num_attention_heads = 2,
                num_key_value_heads = 1,
                head_dim = 2,
                max_position_embeddings = 16,
                rms_norm_eps = 1e-5,
                rope_theta = 10000,
                attention_bias = false,
                mlp_bias = false,
                tie_word_embeddings = false,
                hidden_act = "silu"
            }));
            var dataPath = Path.Combine(root, "train.jsonl");
            File.WriteAllText(dataPath,
                """
                {"tokens":[1,2,3],"labels":[-100,-100,3],"loss_weights":[0,0,1],"candidate_masks":[null,null,[3,4]]}
                """);
            var vocabularyPath = Path.Combine(root, "ime_vocab.json");
            File.WriteAllText(vocabularyPath,
                """{"tokens":["<PAD>","<BOS>","<EOS>","<SEP>","<UNK>","<SP>","<LATIN>","test"],"special_tokens":["<PAD>","<BOS>","<EOS>","<SEP>","<UNK>","<SP>","<LATIN>"]}""");

            // Exercise the redirected CLI used by the service, including the
            // validation pass before the first optimizer step.
            var start = new ProcessStartInfo("dotnet") {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            foreach (var argument in new[] {
                         typeof(Arguments).Assembly.Location, "train",
                         "--model-config", modelConfigPath, "--model", modelDirectory,
                         "--train-data", dataPath, "--output-dir", Path.Combine(root, "adapter-incorrect"),
                         "--target-modules", "q_proj", "--pad-token-id", "0",
                         "--max-seq-length", "8", "--rank", "2", "--epochs", "1",
                         "--device", "cpu", "--only-train-incorrect"
                     })
                start.ArgumentList.Add(argument);
            if (!useCandidateLoss)
                start.ArgumentList.Add("--no-candidate-loss");
            using (var process = Process.Start(start) ?? throw new InvalidOperationException("CLI did not start")) {
                try {
                    var stdout = process.StandardOutput.ReadToEndAsync();
                    var stderr = process.StandardError.ReadToEndAsync();
                    using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(30));
                    await process.WaitForExitAsync(timeout.Token);
                    Assert.True(process.ExitCode == 0, await stderr);
                    var output = await stdout;
                    Assert.Contains("initializing training backend", output);
                    Assert.Contains("validating=0/1 epoch=0", output);
                    Assert.Contains("validating=1/1 epoch=0", output);
                    Assert.Contains("validating=1/1 epoch=1", output);
                } finally {
                    if (!process.HasExited) {
                        process.Kill(entireProcessTree: true);
                        await process.WaitForExitAsync();
                    }
                }
            }

            Trainer.Train(new TrainConfig {
                ModelConfigPath = modelConfigPath,
                ModelPath = modelDirectory,
                TrainDataPath = dataPath,
                OutputDirectory = outputDirectory,
                TargetModules = new HashSet<string>(StringComparer.Ordinal) { "q_proj" },
                PadTokenId = 0,
                MaxSequenceLength = 8,
                Rank = 2,
                BatchSize = 1,
                MaxSteps = 1,
                UseCandidateLoss = useCandidateLoss,
                Device = "cpu",
                DType = "float32"
            });

            Assert.True(File.Exists(Path.Combine(outputDirectory, "adapter_config.json")));
            Assert.True(File.Exists(Path.Combine(outputDirectory, "training_state.json")));
            using (var state = JsonDocument.Parse(
                       File.ReadAllBytes(Path.Combine(outputDirectory, "training_state.json")))) {
                Assert.Equal(2e-4, state.RootElement.GetProperty("learning_rate").GetDouble());
                var loss = state.RootElement.GetProperty("loss").GetDouble();
                Assert.Equal(!useCandidateLoss, loss > Math.Log(4));
            }
            Tensor? firstTrainedWeight = null;
            var adapter = SafeTensors.LoadModel(Path.Combine(outputDirectory, "adapter_model.safetensors"));
            try {
                Assert.Equal(2, adapter.Count);
                Assert.Contains("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", adapter);
                Assert.Contains("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", adapter);
                firstTrainedWeight = adapter[
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].clone();
            } finally {
                foreach (var tensor in adapter.Values)
                    tensor.Dispose();
            }

            try {
                Trainer.Train(new TrainConfig {
                    ModelConfigPath = modelConfigPath,
                    ModelPath = modelDirectory,
                    TrainDataPath = dataPath,
                    OutputDirectory = tailOutputDirectory,
                    TargetModules = new HashSet<string>(StringComparer.Ordinal) { "q_proj" },
                    PadTokenId = 0,
                    MaxSequenceLength = 8,
                    Rank = 2,
                    BatchSize = 1,
                    GradientAccumulationSteps = 4,
                    MaxSteps = 1,
                    UseCandidateLoss = useCandidateLoss,
                    Device = "cpu",
                    DType = "float32"
                });
                var tail = SafeTensors.LoadModel(
                    Path.Combine(tailOutputDirectory, "adapter_model.safetensors"));
                try {
                    Assert.True(torch.allclose(firstTrainedWeight,
                        tail["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"],
                        rtol: 1e-5, atol: 1e-6));
                } finally {
                    foreach (var tensor in tail.Values)
                        tensor.Dispose();
                }

                Trainer.Train(new TrainConfig {
                    ModelConfigPath = modelConfigPath,
                    ModelPath = modelDirectory,
                    TrainDataPath = dataPath,
                    OutputDirectory = resumedOutputDirectory,
                    ResumeAdapterDirectory = outputDirectory,
                    TargetModules = new HashSet<string>(StringComparer.Ordinal) { "q_proj" },
                    PadTokenId = 0,
                    MaxSequenceLength = 8,
                    Rank = 2,
                    BatchSize = 1,
                    MaxSteps = 1,
                    UseCandidateLoss = useCandidateLoss,
                    Device = "cpu",
                    DType = "float32"
                });
                var resumed = SafeTensors.LoadModel(
                    Path.Combine(resumedOutputDirectory, "adapter_model.safetensors"));
                try {
                    Assert.False(torch.allclose(
                        firstTrainedWeight,
                        resumed["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]));
                } finally {
                    foreach (var tensor in resumed.Values)
                        tensor.Dispose();
                }
            } finally {
                firstTrainedWeight?.Dispose();
            }

            var ggufPath = Path.Combine(root, "model-with-adapter-f32.gguf");
            var export = GgufExporter.Export(new GgufExportConfig {
                ModelConfigPath = modelConfigPath,
                ModelPath = modelDirectory,
                VocabularyPath = vocabularyPath,
                AdapterDirectory = outputDirectory,
                OutputPath = ggufPath,
                OutputType = GgufOutputType.Float32
            });
            var ggufHeader = File.ReadAllBytes(ggufPath)[..8];
            Assert.Equal(new byte[] { (byte)'G', (byte)'G', (byte)'U', (byte)'F' }, ggufHeader[..4]);
            Assert.Equal(3, BitConverter.ToInt32(ggufHeader, 4));
            Assert.Equal(64, export.OutputSha256.Length);
        } finally {
            foreach (var tensor in weights.Values)
                tensor.Dispose();
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    private static string TemporaryPath(string suffix) =>
        Path.Combine(Path.GetTempPath(), $"llavon-lora-{Guid.NewGuid():N}{suffix}");
}
