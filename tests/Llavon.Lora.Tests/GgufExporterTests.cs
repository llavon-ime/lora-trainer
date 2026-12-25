using System.Text;
using System.Text.Json;
using TorchSharp;
using Xunit;
using static TorchSharp.torch;

namespace Llavon.Lora.Tests;

public sealed class GgufExporterTests {
    private static readonly string[] Tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEP>", "<0x61>", "a", "b"];

    [Fact]
    public void TiedCheckpointExportsWithoutOutputTensor() {
        var root = CreateModel(tied: true, out var configPath);
        try {
            var vocabularyPath = Path.Combine(root, "vocab.json");
            File.WriteAllText(vocabularyPath, JsonSerializer.Serialize(new {
                tokens = Tokens,
                token_types = new[] { 3, 3, 3, 3, 4, 6, 1, 1 },
                add_bos_token = false
            }));
            var outputPath = Path.Combine(root, "model.gguf");

            GgufExporter.Export(new GgufExportConfig {
                ModelConfigPath = configPath,
                ModelPath = root,
                VocabularyPath = vocabularyPath,
                OutputPath = outputPath,
                ContextLength = 8,
                OutputType = GgufOutputType.Float32
            });

            var gguf = GgufHeader.Read(outputPath);
            Assert.DoesNotContain("output.weight", gguf.TensorNames);
            Assert.Contains("token_embd.weight", gguf.TensorNames);
            Assert.Equal(8u, gguf.Metadata["llama.context_length"]);
            Assert.Equal(1u, gguf.Metadata["llama.attention.head_count_kv"]);
            Assert.Equal(false, gguf.Metadata["tokenizer.ggml.add_bos_token"]);
            Assert.Equal(new[] { 3, 3, 3, 3, 4, 6, 1, 1 }, gguf.Metadata["tokenizer.ggml.token_type"]);
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void LegacyVocabularyKeepsInferredMetadata() {
        var root = CreateModel(tied: false, out var configPath);
        try {
            var vocabularyPath = Path.Combine(root, "vocab.json");
            File.WriteAllText(vocabularyPath, JsonSerializer.Serialize(new { tokens = Tokens }));
            var outputPath = Path.Combine(root, "model.gguf");

            GgufExporter.Export(new GgufExportConfig {
                ModelConfigPath = configPath,
                ModelPath = root,
                VocabularyPath = vocabularyPath,
                OutputPath = outputPath,
                OutputType = GgufOutputType.Float32
            });

            var gguf = GgufHeader.Read(outputPath);
            Assert.Contains("output.weight", gguf.TensorNames);
            Assert.Equal(16u, gguf.Metadata["llama.context_length"]);
            Assert.Equal(true, gguf.Metadata["tokenizer.ggml.add_bos_token"]);
            Assert.Equal(new[] { 3, 3, 3, 3, 4, 4, 1, 1 }, gguf.Metadata["tokenizer.ggml.token_type"]);
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(17)]
    public void ContextLengthOutsideModelRangeIsRejected(long contextLength) {
        var root = CreateModel(tied: true, out var configPath);
        try {
            var vocabularyPath = Path.Combine(root, "vocab.json");
            File.WriteAllText(vocabularyPath, JsonSerializer.Serialize(new { tokens = Tokens }));

            Assert.Throws<ArgumentException>(() => GgufExporter.Export(new GgufExportConfig {
                ModelConfigPath = configPath,
                ModelPath = root,
                VocabularyPath = vocabularyPath,
                OutputPath = Path.Combine(root, "model.gguf"),
                ContextLength = contextLength,
                OutputType = GgufOutputType.Float32
            }));
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void TokenTypeCountMustMatchTokens() {
        var root = CreateModel(tied: true, out var configPath);
        try {
            var vocabularyPath = Path.Combine(root, "vocab.json");
            File.WriteAllText(vocabularyPath, JsonSerializer.Serialize(new {
                tokens = Tokens,
                token_types = new[] { 3, 3 }
            }));

            Assert.Throws<InvalidDataException>(() => GgufExporter.Export(new GgufExportConfig {
                ModelConfigPath = configPath,
                ModelPath = root,
                VocabularyPath = vocabularyPath,
                OutputPath = Path.Combine(root, "model.gguf"),
                OutputType = GgufOutputType.Float32
            }));
        } finally {
            Directory.Delete(root, recursive: true);
        }
    }

    private static string CreateModel(bool tied, out string configPath) {
        var root = Path.Combine(Path.GetTempPath(), $"llavon-lora-gguf-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        var weights = new Dictionary<string, Tensor>(StringComparer.Ordinal) {
            ["model.embed_tokens.weight"] = torch.randn(8, 4),
            ["model.layers.0.input_layernorm.weight"] = torch.ones(4),
            ["model.layers.0.post_attention_layernorm.weight"] = torch.ones(4),
            ["model.layers.0.self_attn.q_proj.weight"] = torch.randn(4, 4),
            ["model.layers.0.self_attn.k_proj.weight"] = torch.randn(2, 4),
            ["model.layers.0.self_attn.v_proj.weight"] = torch.randn(2, 4),
            ["model.layers.0.self_attn.o_proj.weight"] = torch.randn(4, 4),
            ["model.layers.0.mlp.gate_proj.weight"] = torch.randn(8, 4),
            ["model.layers.0.mlp.up_proj.weight"] = torch.randn(8, 4),
            ["model.layers.0.mlp.down_proj.weight"] = torch.randn(4, 8),
            ["model.norm.weight"] = torch.ones(4)
        };
        if (!tied)
            weights.Add("lm_head.weight", torch.randn(8, 4));
        try {
            SafeTensors.Save(Path.Combine(root, "model.safetensors"), weights);
        } finally {
            foreach (var tensor in weights.Values)
                tensor.Dispose();
        }

        configPath = Path.Combine(root, "config.json");
        File.WriteAllText(configPath, JsonSerializer.Serialize(new {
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
            rope_theta = 500000,
            attention_bias = false,
            mlp_bias = false,
            tie_word_embeddings = tied,
            hidden_act = "silu"
        }));
        return root;
    }

    private sealed record GgufHeader(IReadOnlyDictionary<string, object> Metadata, IReadOnlyList<string> TensorNames) {
        public static GgufHeader Read(string path) {
            using var reader = new BinaryReader(File.OpenRead(path), Encoding.UTF8);
            Assert.Equal(0x46554747u, reader.ReadUInt32());
            Assert.Equal(3u, reader.ReadUInt32());
            var tensorCount = reader.ReadUInt64();
            var metadataCount = reader.ReadUInt64();
            var metadata = new Dictionary<string, object>(StringComparer.Ordinal);
            for (var index = 0UL; index < metadataCount; ++index) {
                var key = ReadString(reader);
                metadata[key] = ReadValue(reader, reader.ReadUInt32());
            }
            var names = new List<string>();
            for (var index = 0UL; index < tensorCount; ++index) {
                names.Add(ReadString(reader));
                var dimensions = reader.ReadUInt32();
                for (var dimension = 0u; dimension < dimensions; ++dimension)
                    reader.ReadUInt64();
                reader.ReadUInt32();
                reader.ReadUInt64();
            }
            return new GgufHeader(metadata, names);
        }

        private static string ReadString(BinaryReader reader) =>
            Encoding.UTF8.GetString(reader.ReadBytes(checked((int)reader.ReadUInt64())));

        private static object ReadValue(BinaryReader reader, uint type) => type switch {
            4 => reader.ReadUInt32(),
            5 => reader.ReadInt32(),
            6 => reader.ReadSingle(),
            7 => reader.ReadByte() != 0,
            8 => ReadString(reader),
            9 => ReadArray(reader),
            _ => throw new InvalidDataException($"unexpected GGUF metadata type {type}")
        };

        private static object ReadArray(BinaryReader reader) {
            var elementType = reader.ReadUInt32();
            var count = checked((int)reader.ReadUInt64());
            var values = Enumerable.Range(0, count).Select(_ => ReadValue(reader, elementType)).ToArray();
            return elementType == 5 ? values.Cast<int>().ToArray() : values;
        }
    }
}
