using System.Globalization;
using System.Text;
using Grove.Core;
using Microsoft.Win32.SafeHandles;

namespace Grove.Data;

/// <summary>Lines of a text file that may be larger than the memory. Only the place of each line is remembered. The file must be UTF-8. Blank lines are left out.</summary>
/// <remarks>Use it to train on a large file with one text per line.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="TextFile" /></example>
public sealed class TextFile : IDataset<string>, IDisposable {
    private readonly RowIndex rows;

    /// <summary>Finds the lines.</summary>
    /// <param name="path">File to read.</param>
    public TextFile(string path) => rows = new RowIndex(path, null, quotes: false);

    /// <inheritdoc/>
    public int Count => rows.Count;

    /// <inheritdoc/>
    public string this[int index] => rows[index];

    /// <inheritdoc/>
    public void Dispose() => rows.Dispose();
}

/// <summary>Rows of a CSV or TSV file that may be larger than the memory. For files that fit, <see cref="CsvTable"/> offers more. The file must be UTF-8.</summary>
/// <remarks>Use it for tables that are too large for the memory. For all others, <see cref="CsvTable"/> can do more. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="CsvFile" /></example>
public sealed class CsvFile : IDataset<string[]>, IDisposable {
    private readonly RowIndex rows;
    private readonly char separator;
    private readonly bool quotes;
    private readonly int firstRow;

    /// <summary>Finds the rows.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="hasHeader">The first row holds column names.</param>
    /// <param name="separator">Character between fields, or null to use a tab for .tsv and .tab files and a comma for others.</param>
    /// <param name="quotes">Fields may be wrapped in double quotes.</param>
    public CsvFile(string path, bool hasHeader = true, char? separator = null, bool quotes = true) {
        this.separator = separator ?? CsvTable.UsualSeparator(path);
        this.quotes = quotes;
        if (this.separator > 127) {
            throw new ArgumentException("The separator must be a plain character such as a comma, semicolon or tab.", nameof(separator));
        }
        rows = new RowIndex(path, (byte) this.separator, quotes);
        if (rows.Count is 0) {
            rows.Dispose();
            throw new InvalidDataException($"{path}: The table is empty.");
        }
        string[] first = CsvTable.ParseRow(rows[0], this.separator, quotes);
        Columns = hasHeader ? first : [.. first.Select((_, index) => index.ToString(CultureInfo.InvariantCulture))];
        firstRow = hasHeader ? 1 : 0;
    }

    /// <summary>Column names. Without a header they are "0", "1" and so on.</summary>
    public string[] Columns { get; }

    /// <inheritdoc/>
    public int Count => rows.Count - firstRow;

    /// <inheritdoc/>
    public string[] this[int index] {
        get {
            string[] fields = CsvTable.ParseRow(rows[index + firstRow], separator, quotes);
            return fields.Length == Columns.Length ? fields
                : throw new InvalidDataException($"Data row {index + 1} has {fields.Length} fields instead of {Columns.Length}.");
        }
    }

    /// <summary>Turns each row into a training sample when it is used. Empty fields become NaN.</summary>
    /// <param name="inputs">Numeric columns for the input.</param>
    /// <param name="target">Numeric column to predict.</param>
    /// <returns>Samples with inputs shaped [columns] and a single number as target.</returns>
    public IDataset<Sample> ToSamples(string[] inputs, string target) {
        int[] positions = Array.ConvertAll(inputs, Find);
        int wanted = Find(target);
        return new MapDataset<string[], Sample>(this, row => new Sample(
            Tensor.FromArray(Array.ConvertAll(positions, position => CsvTable.ParseNumber(row[position], Columns[position])), positions.Length),
            Tensor.Full(CsvTable.ParseNumber(row[wanted], target))));
    }

    /// <inheritdoc/>
    public void Dispose() => rows.Dispose();

    private int Find(string column) {
        int index = Array.IndexOf(Columns, column);
        return index >= 0 ? index : throw new ArgumentException($"There is no column '{column}'. Columns: {string.Join(", ", Columns)}.", nameof(column));
    }
}

/// <summary>Remembers where each row of a file starts, and reads single rows. Several threads may read at once.</summary>
sealed class RowIndex : IDisposable {
    private readonly SafeFileHandle file;
    private readonly List<(long Start, int Length)> rows = [];

    /// <summary>Scans the whole file once.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="separator">Byte between fields, or null for plain text.</param>
    /// <param name="quotes">Quoted fields may hold line breaks.</param>
    public RowIndex(string path, byte? separator, bool quotes) {
        file = File.OpenHandle(path);
        try {
            Scan(path, separator, quotes);
        } catch {
            file.Dispose();
            throw;
        }
    }

    public int Count => rows.Count;

    public string this[int index] {
        get {
            (long start, int length) = rows[index];
            byte[] bytes = new byte[length];
            for (int done = 0; done < length;) {
                int read = RandomAccess.Read(file, bytes.AsSpan(done), start + done);
                if (read is 0) {
                    throw new InvalidDataException("The file has become shorter while it was open.");
                }
                done += read;
            }
            return Encoding.UTF8.GetString(bytes);
        }
    }

    public void Dispose() => file.Dispose();

    private void Scan(string path, byte? separator, bool quotes) {
        byte[] block = new byte[1 << 20];
        long position = 0, start = 0;
        bool quoted = false, fieldStarts = true, hasContent = false;
        byte previous = 0;
        for (int count; (count = RandomAccess.Read(file, block, position)) > 0; position += count) {
            int first = 0;
            if (position is 0) {
                if (block.AsSpan(0, count) is [0xFF, 0xFE, ..] or [0xFE, 0xFF, ..]) {
                    throw new NotSupportedException($"{path} is UTF-16 text. Save it as UTF-8 first.");
                }
                start = first = block.AsSpan(0, count).StartsWith(Encoding.UTF8.Preamble) ? 3 : 0;
            }
            for (int i = first; i < count; i++) {
                byte value = block[i];
                if (value is (byte) '"' && quotes && (quoted || fieldStarts)) {
                    // A doubled quote inside a field closes and opens it again, which changes nothing.
                    quoted = !quoted;
                    fieldStarts = !quoted;
                    hasContent = true;
                } else if (value is (byte) '\n' && !quoted) {
                    Add(position + i);
                    start = position + i + 1;
                    fieldStarts = true;
                } else if (!quoted) {
                    fieldStarts = value == separator;
                    hasContent |= value is not (byte) '\r' && (separator is not null || value is not ((byte) ' ' or (byte) '\t'));
                }
                previous = value;
            }
        }
        if (quoted) {
            throw new InvalidDataException($"{path}: A quoted field is never closed. If quotes are normal characters in this file, pass quotes: false.");
        }
        Add(position);

        void Add(long end) {
            if (hasContent) {
                rows.Add((start, checked((int) (end - start)) - (previous is (byte) '\r' ? 1 : 0)));
            }
            hasContent = false;
        }
    }
}
