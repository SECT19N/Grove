using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Models;
using Grove.Nn;
using Grove.Train;

namespace Grove.Samples;

/// <summary>The shortest way from data to a saved model.</summary>
static class ShortSample {
    /// <summary>Trains on handwritten digits, saves the model, and uses the file like a program that knows nothing about the network.</summary>
    /// <param name="arguments">Optional MNIST folder.</param>
    public static void Run(string[] arguments) {
        string folder = arguments.Length > 0 ? arguments[0] : Download.DefaultFolder("mnist");
        LabelledImages training = BuiltInDatasets.Mnist(folder, training: true, download: true), test = BuiltInDatasets.Mnist(folder, training: false, download: true);

        Module model = Networks.LeNet(10);
        model.Fit(training, new CrossEntropyLoss(), epochs: 3, validation: test);
        ModelFile.Save(Path.Combine(folder, "digits.safetensors"), model);

        Module loaded = ModelFile.Load(Path.Combine(folder, "digits.safetensors"));
        Console.WriteLine($"\nLoaded again, without code for the network: {loaded.Evaluate(test, new CrossEntropyLoss())}");
    }
}
