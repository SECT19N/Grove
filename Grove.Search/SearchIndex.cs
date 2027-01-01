using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Grove.IO;

namespace Grove.Search;

/// <summary>What every index has in common: entries with an id and a text, which can be removed and saved.</summary>
/// <remarks>Several threads may search at the same time, but not while entries are added or removed.</remarks>
public abstract class SearchIndex {
    const string KindKey = "search index", NextKey = "next id";

    /// <summary>Fewer gaps than this are never worth the work of closing them.</summary>
    const int FewGaps = 64;

    private readonly Dictionary<int, int> rowOf = [];
    private readonly List<int> ids = [];
    private readonly List<string> texts = [];
    private readonly List<bool> gaps = [];
    private int nextId;

    private protected SearchIndex() {
    }

    /// <summary>Number of entries.</summary>
    public int Count => rowOf.Count;

    /// <summary>Ids of all entries, in the order in which they were added.</summary>
    public IEnumerable<int> Ids => ids.Where((_, row) => !gaps[row]);

    /// <summary>Whether there is an entry with this id.</summary>
    /// <param name="id">The id.</param>
    /// <returns>True if there is one.</returns>
    public bool Contains(int id) => rowOf.ContainsKey(id);

    /// <summary>What was stored with an entry.</summary>
    /// <param name="id">Its id.</param>
    /// <returns>The text.</returns>
    public string TextOf(int id) => texts[RowOf(id)];

    /// <summary>Removes an entry. The ids of the others stay as they are.</summary>
    /// <param name="id">Its id.</param>
    /// <returns>False if there is none with this id.</returns>
    public bool Remove(int id) {
        if (!rowOf.Remove(id, out int row)) {
            return false;
        }
        gaps[row] = true;
        texts[row] = "";
        if (Rows - Count is int empty && empty >= FewGaps && empty > Count) {
            CloseGaps();
        }
        return true;
    }

    /// <summary>Writes the index to a file. An existing file is replaced only once the new one is complete.</summary>
    /// <param name="path">File to create or replace. It is a safetensors file with any ending you like.</param>
    public void Save(string path) {
        Dictionary<string, StoredArray> arrays = new() {
            ["ids"] = Store<int>("I32", CollectionsMarshal.AsSpan(ids), Rows), ["gaps"] = Store<byte>("U8", gaps.Select(gap => (byte) (gap ? 1 : 0)).ToArray(), Rows)
        };
        StoreTexts(arrays, "texts", texts);
        Dictionary<string, string> notes = new() { [KindKey] = GetType().Name, [NextKey] = nextId.ToString(CultureInfo.InvariantCulture) };
        Write(arrays, notes);
        Safetensors.SaveStored(path, arrays, notes);
    }

    /// <summary>Places in use, with those of removed entries.</summary>
    private protected int Rows => ids.Count;

    private protected bool IsGap(int row) => gaps[row];

    private protected int IdOf(int row) => ids[row];

    private protected int RowOf(int id) => rowOf.TryGetValue(id, out int row) ? row : throw new KeyNotFoundException($"The index has no entry with the id {id}.");

    /// <summary>Checks new entries before anything changes.</summary>
    private protected void CheckNew(IReadOnlyList<string> newTexts, IReadOnlyList<int>? newIds) {
        if (newIds is null) {
            _ = checked(nextId + newTexts.Count);
            return;
        }
        if (newIds.Count != newTexts.Count) {
            throw new ArgumentException($"There are {newTexts.Count} entries, but {newIds.Count} ids.", nameof(newIds));
        }
        HashSet<int> seen = [];
        foreach (int id in newIds) {
            if (id is < 0 or int.MaxValue) {
                throw new ArgumentOutOfRangeException(nameof(newIds), $"An id must be between 0 and {int.MaxValue - 1}, not {id}.");
            }
            if (Contains(id) || !seen.Add(id)) {
                throw new ArgumentException($"There are two entries with the id {id}. Remove the old one first.", nameof(newIds));
            }
        }
    }

    /// <summary>Adds entries that were checked.</summary>
    private protected IReadOnlyList<int> AddEntries(IReadOnlyList<string> newTexts, IReadOnlyList<int>? newIds) {
        int[] given = newIds is null ? [.. Enumerable.Range(nextId, newTexts.Count)] : [.. newIds];
        foreach ((int i, int id) in given.Index()) {
            rowOf.Add(id, Rows);
            ids.Add(id);
            texts.Add(newTexts[i]);
            gaps.Add(false);
            nextId = Math.Max(nextId, id + 1);
        }
        return given;
    }

    private protected IReadOnlyList<SearchHit> Results(BestFinds found) => [.. found.Sorted().Select(entry => new SearchHit(entry.Id, TextOf(entry.Id), entry.Score))];

    /// <summary>Moves the entries together after many were removed.</summary>
    private void CloseGaps() {
        int[] kept = [.. Enumerable.Range(0, Rows).Where(row => !gaps[row])];
        Keep(kept);
        int[] keptIds = [.. kept.Select(row => ids[row])];
        string[] keptTexts = [.. kept.Select(row => texts[row])];
        int next = nextId;
        rowOf.Clear();
        ids.Clear();
        texts.Clear();
        gaps.Clear();
        AddEntries(keptTexts, keptIds);
        nextId = next;
    }

    /// <summary>Keeps only these rows, in this order.</summary>
    private protected abstract void Keep(int[] kept);

    /// <summary>Adds what this kind of index stores.</summary>
    private protected abstract void Write(Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes);

    /// <summary>Reads a file of one kind of index.</summary>
    private protected static T Read<T>(string path, Func<StoredFile, T> create, Action<T, StoredFile> fill) where T : SearchIndex {
        (Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) = Safetensors.LoadStored(path);
        StoredFile file = new(path, arrays, notes);
        if (!notes.TryGetValue(KindKey, out string? kind)) {
            throw new InvalidDataException($"{path} does not hold a search index.");
        }
        if (kind != typeof(T).Name) {
            throw new InvalidDataException($"{path} holds a {kind}, not a {typeof(T).Name}.");
        }
        T index = create(file);
        int[] ids = file.Numbers<int>("ids", "I32");
        byte[] gaps = file.Numbers<byte>("gaps", "U8", ids.Length);
        string[] texts = file.Texts("texts");
        file.Check(texts.Length == ids.Length, "the number of its texts and ids differs");
        index.nextId = file.Whole(NextKey);
        foreach ((int row, int id) in ids.Index()) {
            file.Check(id >= 0 && id < index.nextId && (gaps[row] is 1 || index.rowOf.TryAdd(id, row)), $"the id {id} is there twice or too large");
            index.ids.Add(id);
            index.texts.Add(texts[row]);
            index.gaps.Add(gaps[row] is 1);
        }
        fill(index, file);
        return index;
    }

    private protected static StoredArray Store<T>(string type, ReadOnlySpan<T> numbers, params int[] shape) where T : unmanaged => new(type, shape, MemoryMarshal.AsBytes(numbers).ToArray());

    /// <summary>Stores texts as one long run of bytes and the length of each.</summary>
    private protected static void StoreTexts(Dictionary<string, StoredArray> arrays, string name, IReadOnlyList<string> values) {
        byte[][] bytes = [.. values.Select(Encoding.UTF8.GetBytes)];
        foreach ((int piece, byte[][] part) in Pieces(bytes).Index()) {
            byte[] joined = [.. part.SelectMany(text => text)];
            arrays[$"{name}.{piece}"] = new StoredArray("U8", [joined.Length], joined);
            arrays[$"{name}.{piece}.lengths"] = Store<int>("I32", part.Select(text => text.Length).ToArray(), part.Length);
        }
    }

    /// <summary>Cuts a long list, because one array cannot hold more than 2 GB.</summary>
    static IEnumerable<byte[][]> Pieces(byte[][] texts) {
        const int Largest = 1 << 28;
        for (int start = 0, end = 0; start < texts.Length; start = end) {
            long size = 0;
            while (end < texts.Length && (end == start || size + texts[end].Length <= Largest)) {
                size += texts[end++].Length;
            }
            yield return texts[start..end];
        }
    }
}

/// <summary>A file that was read, with checks that name the file in every error.</summary>
sealed class StoredFile(string path, Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) {
    public void Check([DoesNotReturnIf(false)] bool isRight, string problem) {
        if (!isRight) {
            throw new InvalidDataException($"{path} is damaged: {problem}.");
        }
    }

    public bool Has(string name) => arrays.ContainsKey(name);

    public bool HasNote(string name) => notes.ContainsKey(name);

    public string Note(string name) {
        Check(notes.TryGetValue(name, out string? value), $"it has no '{name}'");
        return value;
    }

    public int Whole(string name) {
        Check(int.TryParse(Note(name), NumberStyles.None, CultureInfo.InvariantCulture, out int value), $"'{name}' is no number");
        return value;
    }

    /// <summary>The bytes of an array. They belong to the caller.</summary>
    public byte[] Bytes(string name, string type, params ReadOnlySpan<int> shape) {
        Check(arrays.TryGetValue(name, out StoredArray? stored), $"'{name}' is missing");
        Check(stored.Type == type && (shape.Length is 0 || shape.SequenceEqual(stored.Shape)), $"'{name}' is {stored.Type} [{string.Join(", ", stored.Shape)}] and not {type} [{string.Join(", ", shape.ToArray())}]");
        return stored.Bytes;
    }

    public T[] Numbers<T>(string name, string type, params ReadOnlySpan<int> shape) where T : unmanaged => MemoryMarshal.Cast<byte, T>(Bytes(name, type, shape)).ToArray();

    public string[] Texts(string name) {
        List<string> texts = [];
        for (int piece = 0; Has($"{name}.{piece}"); piece++) {
            byte[] joined = Bytes($"{name}.{piece}", "U8");
            int start = 0;
            foreach (int length in Numbers<int>($"{name}.{piece}.lengths", "I32")) {
                Check(length >= 0 && length <= joined.Length - start, $"the lengths of '{name}' do not fit");
                texts.Add(Encoding.UTF8.GetString(joined, start, length));
                start += length;
            }
            Check(start == joined.Length, $"the lengths of '{name}' do not fit");
        }
        return [.. texts];
    }
}
