using System.Text.Json;
using TorchSharp;
using Xunit;
using static TorchSharp.torch;

namespace Llavon.Lora.Tests;

public sealed class AttentionMaskTests {
    [Fact]
    public void PaddingDoesNotChangeValidPositions() {
        var root = Path.Combine(Path.GetTempPath(), $"llavon-lora-mask-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try {
            using var model = CreateModel(root);
            model.eval();
            using var noGrad = torch.no_grad();
            long[] sequence = [1, 2, 3, 4, 5];

            using var plainTokens = torch.tensor(sequence, dtype: ScalarType.Int64).unsqueeze(0);
            using var plainMask = torch.ones(1, 5, dtype: ScalarType.Bool);
            using var expected = model.call(plainTokens, plainMask);

            using var rightTokens = torch.tensor(new long[,] { { 1, 2, 3, 4, 5, 0, 0 }, { 1, 2, 3, 4, 5, 6, 7 } });
            using var rightMask = torch.tensor(new[,] {
                { true, true, true, true, true, false, false },
                { true, true, true, true, true, true, true }
            });
            using var right = model.call(rightTokens, rightMask);
            Assert.True(torch.allclose(expected[0], right[0].narrow(0, 0, 5), rtol: 1e-4, atol: 1e-5));

            using var leftTokens = torch.tensor(new long[,] { { 0, 0, 1, 2, 3, 4, 5 } });
            using var leftMask = torch.tensor(new[,] { { false, false, true, true, true, true, true } });
            using var left = model.call(leftTokens, leftMask);
            Assert.False(left.isnan().any().item<bool>());
            Assert.True(torch.allclose(expected[0], left[0].narrow(0, 2, 5), rtol: 1e-4, atol: 1e-5));
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void PackedBatchPlacesSamplesFirstFit() {
        TrainingSample[] samples = [Sample([1, 2, 3]), Sample([4, 5, 6, 7]), Sample([1, 3])];
        using var batch = Dataset.MakePackedBatch(samples, [0, 1, 2], 0, 6);
        Assert.Equal([new SamplePlacement(0, 0, 3), new SamplePlacement(1, 0, 4), new SamplePlacement(0, 3, 2)],
            batch.Placements);
        Assert.Equal([2L, 5L], batch.Tokens.shape);
        Assert.Equal(-100L, batch.Labels[0, 3].item<long>());
        Assert.Equal(0f, batch.LossWeights[0, 3].item<float>());
        using var layout = batch.Layout(torch.CPU);
        Assert.Equal([0L, 1L, 2L, 0L, 1L], layout.Positions[0].data<long>().ToArray());
        Assert.Equal([0L, 0L, 0L, 1L, 1L], layout.Documents[0].data<long>().ToArray());
        Assert.Equal([0L, 0L, 0L, 0L, -1L], layout.Documents[1].data<long>().ToArray());
    }

    [Fact]
    public void PackedBatchMatchesOneSamplePerRow() {
        var root = Path.Combine(Path.GetTempPath(), $"llavon-lora-pack-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try {
            using var model = CreateModel(root);
            model.eval();
            using var noGrad = torch.no_grad();
            TrainingSample[] samples = [Sample([1, 2, 3, 4]), Sample([5, 6, 7]), Sample([2, 4, 6, 1, 3])];
            int[] indices = [0, 1, 2];
            using var separate = Dataset.MakeBatch(samples, indices, 0);
            using var packed = Dataset.MakePackedBatch(samples, indices, 0, 16);
            Assert.Equal(1L, packed.Tokens.shape[0]);

            using var separateLogits = Logits(model, separate);
            using var packedLogits = Logits(model, packed);
            foreach (var (expected, actual) in separate.Placements.Zip(packed.Placements)) {
                Assert.True(torch.allclose(
                    separateLogits[expected.Row].narrow(0, expected.Offset, expected.Length),
                    packedLogits[actual.Row].narrow(0, actual.Offset, actual.Length),
                    rtol: 1e-4, atol: 1e-5));
            }
            using var separateLoss = Trainer.CandidateConstrainedLoss(separateLogits, separate);
            using var packedLoss = Trainer.CandidateConstrainedLoss(packedLogits, packed);
            Assert.Equal(separateLoss.item<float>(), packedLoss.item<float>(), 5);
            Assert.Equal(
                Trainer.FindIncorrectPredictionPositions(separateLogits, separate),
                Trainer.FindIncorrectPredictionPositions(packedLogits, packed));
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    private static Tensor Logits(LlamaForCausalLm model, TrainingBatch batch) {
        using var layout = batch.Layout(torch.CPU);
        using var hidden = model.HiddenStates(batch.Tokens, layout);
        return model.ProjectVocabulary(hidden);
    }

    private static TrainingSample Sample(long[] tokens) => new(
        tokens,
        [-100, .. tokens.Skip(1)],
        [0, .. tokens.Skip(1).Select(_ => 1f)],
        tokens.Select(_ => true).ToArray(),
        new long[]?[tokens.Length]);

    private static LlamaForCausalLm CreateModel(string root) {
        torch.manual_seed(7);
        var weights = new Dictionary<string, Tensor>(StringComparer.Ordinal) {
            ["model.embed_tokens.weight"] = torch.randn(8, 8),
            ["model.layers.0.input_layernorm.weight"] = torch.ones(8),
            ["model.layers.0.post_attention_layernorm.weight"] = torch.ones(8),
            ["model.layers.0.self_attn.q_proj.weight"] = torch.randn(8, 8),
            ["model.layers.0.self_attn.k_proj.weight"] = torch.randn(4, 8),
            ["model.layers.0.self_attn.v_proj.weight"] = torch.randn(4, 8),
            ["model.layers.0.self_attn.o_proj.weight"] = torch.randn(8, 8),
            ["model.layers.0.mlp.gate_proj.weight"] = torch.randn(16, 8),
            ["model.layers.0.mlp.up_proj.weight"] = torch.randn(16, 8),
            ["model.layers.0.mlp.down_proj.weight"] = torch.randn(8, 16),
            ["model.norm.weight"] = torch.ones(8)
        };
        try {
            SafeTensors.Save(Path.Combine(root, "model.safetensors"), weights);
        } finally {
            foreach (var tensor in weights.Values)
                tensor.Dispose();
        }
        var configPath = Path.Combine(root, "config.json");
        File.WriteAllText(configPath, JsonSerializer.Serialize(new {
            model_type = "llama",
            vocab_size = 8,
            hidden_size = 8,
            intermediate_size = 16,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 2,
            max_position_embeddings = 16,
            rms_norm_eps = 1e-5,
            rope_theta = 10000,
            attention_bias = false,
            mlp_bias = false,
            tie_word_embeddings = true,
            hidden_act = "silu"
        }));
        var model = new LlamaForCausalLm(ModelConfig.Load(configPath), 2, 4, 0,
            new HashSet<string>(StringComparer.Ordinal) { "q_proj" });
        model.LoadBaseWeights(root);
        return model;
    }
}
