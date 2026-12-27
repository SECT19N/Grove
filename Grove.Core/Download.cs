using System.Security.Cryptography;

namespace Grove.Core;

/// <summary>Fetches public files once and checks that they are the expected ones.</summary>
/// <remarks>Use it to fetch datasets or weights once and to notice damaged files.</remarks>
public static class Download {
    /// <summary>Usual place for downloaded files, in the user's local application folder.</summary>
    /// <param name="name">Name of a subfolder.</param>
    /// <returns>The path. The folder may not exist yet.</returns>
    public static string DefaultFolder(string name) => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Grove", name);

    /// <summary>Returns the path of a file, downloading it first if that is allowed.</summary>
    /// <param name="folder">Where the file is kept.</param>
    /// <param name="address">Web address of the file.</param>
    /// <param name="checksum">SHA-256 of the file, as hexadecimal digits.</param>
    /// <param name="allowed">False never uses the network.</param>
    /// <param name="name">Name on disk, or null for the end of the address.</param>
    /// <returns>Path of the checked file.</returns>
    public static string Fetch(string folder, string address, string checksum, bool allowed, string? name = null) {
        string path = Path.Combine(folder, name ?? address[(address.LastIndexOf('/') + 1)..]);
        if (File.Exists(path)) {
            CheckSum(path, checksum);
            return path;
        }
        if (!allowed) {
            throw new FileNotFoundException($"{path} is missing. Pass download: true to fetch it from {address}.", path);
        }
        Directory.CreateDirectory(folder);
        string partial = path + ".partial";                      // a stopped download must not look complete
        using (HttpClient client = new() { Timeout = TimeSpan.FromMinutes(30), DefaultRequestHeaders = { { "User-Agent", "dotnet-httpclient/1.0" } } })         // some servers refuse clients without a name
        using (Stream source = client.GetStreamAsync(address).GetAwaiter().GetResult())
        using (FileStream target = File.Create(partial)) {
            source.CopyTo(target);
        }
        CheckSum(partial, checksum);
        File.Move(partial, path, overwrite: true);
        return path;
    }

    static void CheckSum(string path, string expected) {
        using FileStream file = File.OpenRead(path);
        if (!Convert.ToHexString(SHA256.HashData(file)).Equals(expected, StringComparison.OrdinalIgnoreCase)) {
            throw new InvalidDataException($"{path} has the wrong checksum. Delete it and download it again.");
        }
    }
}
