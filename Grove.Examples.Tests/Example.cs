// Examples write files with short names into the current folder, which belongs to the whole process.
[assembly: CollectionBehavior(DisableTestParallelization = true)]

namespace Grove.Examples.Tests;

/// <summary>Base of the examples in the API reference. The website shows the code between the region marks, and the tests check what its comments claim.</summary>
public abstract class Example : IDisposable {
    private readonly string before = Directory.GetCurrentDirectory();
    private readonly string folder = Directory.CreateTempSubdirectory("grove-example-").FullName;

    /// <summary>Gives every example an empty folder and the same random numbers.</summary>
    protected Example() {
        Directory.SetCurrentDirectory(folder);
        Tensor.Seed(1);
    }

    /// <summary>Removes the folder.</summary>
    public void Dispose() {
        Directory.SetCurrentDirectory(before);
        Directory.Delete(folder, recursive: true);
        GC.SuppressFinalize(this);
    }
}
