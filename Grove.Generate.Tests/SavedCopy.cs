using Grove.IO;
using Grove.Nn;

namespace Grove.Generate.Tests;

/// <summary>Checks that a text encoder can be saved in its published format.</summary>
static class SavedCopy {
    static readonly string[] Texts = ["the dogs rain .", "a cat", "the sun the sun the rain"];

    /// <summary>An untouched model gives its old file, and a changed one gives the same vectors after loading it again.</summary>
    /// <param name="folder">Folder with a model.</param>
    /// <param name="isChanged">Whether loading changes some numbers, so that the way back may round them.</param>
    public static void Check(string folder, bool isChanged = false) {
        string copy = Path.Combine(folder, "copy");
        TextEncoder encoder = TextEncoder.Load(folder);
        encoder.Save(copy);
        Dictionary<string, StoredArray> before = Safetensors.LoadStored(Path.Combine(folder, "model.safetensors")).Tensors, after = Safetensors.LoadStored(Path.Combine(copy, "model.safetensors")).Tensors;
        Assert.Equal(before.Keys.Order(), after.Keys.Order());
        Assert.All(before, entry => TestSupport.Check.Close(entry.Value.ToTensor().ToArray(), after[entry.Key].ToTensor(), isChanged ? 1e-6 : 0));
        float[] old = encoder.Embed(Texts).ToArray();

        Tensor.Seed(77);
        foreach (Parameter parameter in encoder.Vectors.Parameters()) {
            parameter.Value = parameter.Value + 0.05f * Tensor.Randn(parameter.Shape);
        }
        Tensor changed = encoder.Embed(Texts);
        Assert.True(changed.ToArray().Zip(old).Max(pair => Math.Abs(pair.First - pair.Second)) > 1e-3);
        encoder.Save(copy);
        TestSupport.Check.Close(changed.ToArray(), TextEncoder.Load(copy).Embed(Texts), 1e-6);
        Directory.Delete(copy, recursive: true);
    }
}
