using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Grove.Core;

namespace Grove.Data;

/// <summary>A table read from a CSV or TSV file.</summary>
/// <remarks>Use it for tables that fit into memory. To train on raw columns with texts, dates and gaps, continue with <see cref="TablePreparation"/>. More in the <see href="https://sect19n.github.io/Grove/guides/tables.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="CsvTable" /></example>
public sealed class CsvTable {
    private readonly List<string[]> rows;

    private CsvTable(string[] columns, List<string[]> rows) {
        Columns = columns;
        this.rows = rows;
    }

    /// <summary>Column names. Without a header they are "0", "1" and so on.</summary>
    public string[] Columns { get; }

    /// <summary>Number of rows without the header.</summary>
    public int RowCount => rows.Count;

    /// <summary>Reads a file.</summary>
    /// <param name="path">File to read.</param>
    /// <param name="hasHeader">The first row holds column names.</param>
    /// <param name="separator">Character between fields, or null to use a tab for .tsv and .tab files and a comma for others.</param>
    /// <param name="quotes">Fields may be wrapped in double quotes. Turn it off for files in which a quote is just a character, as in many text datasets.</param>
    /// <returns>The table.</returns>
    public static CsvTable Load(string path, bool hasHeader = true, char? separator = null, bool quotes = true) {
        using StreamReader reader = new(path);
        try {
            return Read(reader, hasHeader, separator ?? UsualSeparator(path), quotes);
        } catch (InvalidDataException error) {
            throw new InvalidDataException($"{path}: {error.Message}", error);
        }
    }

    /// <summary>Reads from any text source.</summary>
    /// <param name="reader">Text to read.</param>
    /// <param name="hasHeader">The first row holds column names.</param>
    /// <param name="separator">Character between fields.</param>
    /// <param name="quotes">Fields may be wrapped in double quotes.</param>
    /// <returns>The table.</returns>
    public static CsvTable Read(TextReader reader, bool hasHeader = true, char separator = ',', bool quotes = true) {
        List<string[]> rows = [.. ReadRows(reader, separator, quotes)];
        if (rows.Count is 0) {
            throw new InvalidDataException("The table is empty.");
        }
        string[] columns = hasHeader ? rows[0] : [.. rows[0].Select((_, index) => index.ToString(CultureInfo.InvariantCulture))];
        int wrong = rows.FindIndex(row => row.Length != columns.Length);
        if (wrong >= 0) {
            throw new InvalidDataException($"Row {wrong + 1} has {rows[wrong].Length} fields instead of {columns.Length}.");
        }
        return new CsvTable(columns, hasHeader ? rows[1..] : rows);
    }

    /// <summary>Makes a table from texts in memory.</summary>
    /// <param name="columns">Column names.</param>
    /// <param name="rows">One text per column for each row.</param>
    /// <returns>The table.</returns>
    public static CsvTable FromRows(IReadOnlyList<string> columns, IEnumerable<IReadOnlyList<string>> rows) {
        List<string[]> own = [.. rows.Select(row => row.Count == columns.Count ? (string[]) [.. row] : throw new ArgumentException($"A row has {row.Count} fields instead of {columns.Count}.", nameof(rows)))];
        return new CsvTable([.. columns], own);
    }

    /// <summary>Some of the rows as a table of its own.</summary>
    /// <param name="indices">Row numbers from 0, in the wanted order.</param>
    /// <returns>The smaller table.</returns>
    public CsvTable Rows(IEnumerable<int> indices) => new(Columns, [.. indices.Select(index => rows[index])]);

    /// <summary>Divides the rows at random, for example into training and test data.</summary>
    /// <param name="random">Random number source.</param>
    /// <param name="shares">Size of each part. They add up to 1.</param>
    /// <returns>One table per share.</returns>
    public CsvTable[] Split(Random random, params double[] shares)
        => [.. DatasetSplit.Random(new ListDataset<int>([.. Enumerable.Range(0, RowCount)]), random, shares).Select(part => Rows(Enumerable.Range(0, part.Count).Select(i => part[i])))];

    /// <summary>The same table with the values of one column replaced.</summary>
    /// <param name="column">Column name.</param>
    /// <param name="values">One value per row.</param>
    /// <returns>A new table.</returns>
    public CsvTable WithColumn(string column, IReadOnlyList<string> values) {
        int index = Find(column);
        if (values.Count != rows.Count) {
            throw new ArgumentException($"The table has {rows.Count} rows, not {values.Count}.", nameof(values));
        }
        return new CsvTable(Columns, [.. rows.Select((row, number) => (string[]) [.. row[..index], values[number], .. row[(index + 1)..]])]);
    }

    /// <summary>All values of one column as text.</summary>
    /// <param name="column">Column name.</param>
    /// <returns>One value per row.</returns>
    public string[] Column(string column) {
        int index = Find(column);
        return [.. rows.Select(row => row[index])];
    }

    /// <summary>Numeric columns as a tensor. Empty fields become NaN.</summary>
    /// <param name="columns">Column names, in the wanted order.</param>
    /// <returns>Tensor shaped [rows, columns].</returns>
    public Tensor ToTensor(params string[] columns) {
        int[] indices = Array.ConvertAll(columns, Find);
        float[] values = new float[rows.Count * indices.Length];
        for (int row = 0; row < rows.Count; row++) {
            for (int i = 0; i < indices.Length; i++) {
                values[row * indices.Length + i] = ParseNumber(rows[row][indices[i]], $"{columns[i]}, data row {row + 1}");
            }
        }
        return Tensor.FromArray(values, rows.Count, indices.Length);
    }

    /// <summary>A tab for .tsv and .tab files, and a comma for others.</summary>
    internal static char UsualSeparator(string path) => Path.GetExtension(path).ToLowerInvariant() is ".tsv" or ".tab" ? '\t' : ',';

    /// <summary>Splits a single row into its fields.</summary>
    internal static string[] ParseRow(string row, char separator, bool quotes) => ReadRows(new StringReader(row), separator, quotes).Single();

    /// <summary>Reads a number. An empty field becomes NaN.</summary>
    internal static float ParseNumber(string field, string column) {
        string text = field.Trim();
        return text.Length is 0 ? float.NaN
            : float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) ? value
            : throw new InvalidDataException($"'{text}' in column {column} is not a number.");
    }

    private int Find(string column) {
        int index = Array.IndexOf(Columns, column);
        return index >= 0 ? index : throw new ArgumentException($"There is no column '{column}'. Columns: {string.Join(", ", Columns)}.", nameof(column));
    }

    /// <summary>Splits text into rows and fields. Quoted fields may hold separators, line breaks and doubled quotes.</summary>
    private static IEnumerable<string[]> ReadRows(TextReader reader, char separator, bool quotes) {
        List<string> fields = [];
        StringBuilder field = new();
        bool quoted = false, wasQuoted = false;
        while (true) {
            int next = reader.Read();
            char character = (char) next;
            if (quoted) {
                if (next < 0) {
                    throw new InvalidDataException("A quoted field is never closed. If quotes are normal characters in this file, pass quotes: false.");
                }
                if (character is not '"') {
                    field.Append(character);
                } else if (reader.Peek() is '"') {
                    reader.Read();
                    field.Append('"');
                } else {
                    quoted = false;
                }
            } else if (quotes && character is '"' && field.Length is 0 && next >= 0) {
                quoted = wasQuoted = true;
            } else if (next >= 0 && character == separator) {
                fields.Add(field.ToString());
                field.Clear();
            } else if (next < 0 || character is '\n') {
                if (fields.Count > 0 || field.Length > 0 || wasQuoted) {          // blank lines are skipped
                    fields.Add(field.ToString());
                    yield return [.. fields];
                }
                fields.Clear();
                field.Clear();
                wasQuoted = false;
                if (next < 0) {
                    yield break;
                }
            } else if (character is not '\r') {
                field.Append(character);
            }
        }
    }
}

/// <summary>Reads files with one item per line.</summary>
public static class LineFiles {
    /// <summary>Reads a JSON Lines file.</summary>
    /// <typeparam name="T">Type described by each line.</typeparam>
    /// <param name="path">File to read.</param>
    /// <param name="options">Settings of the JSON reader, or null to ignore upper and lower case in names.</param>
    /// <returns>One item per line that is not blank.</returns>
    public static ListDataset<T> ReadJson<T>(string path, JsonSerializerOptions? options = null) {
        options ??= new JsonSerializerOptions(JsonSerializerDefaults.Web) { TypeInfoResolver = JsonSettings.Resolver };
        List<T> items = [];
        int number = 0;
        foreach (string line in File.ReadLines(path)) {
            number++;
            if (string.IsNullOrWhiteSpace(line)) {
                continue;
            }
            try {
                items.Add(JsonSerializer.Deserialize<T>(line, options) ?? throw new JsonException("The line is null."));
            } catch (JsonException error) {
                throw new InvalidDataException($"{path}, line {number}: {error.Message}", error);
            }
        }
        return new ListDataset<T>(items);
    }

    /// <summary>Reads a text file.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>One item per line that is not blank.</returns>
    public static ListDataset<string> ReadText(string path)
        => new([.. File.ReadLines(path).Where(line => !string.IsNullOrWhiteSpace(line))]);
}

/// <summary>Reads and writes WAV files. Samples run from -1 to 1.</summary>
/// <remarks>Use it to write sounds. To read them, <see cref="AudioFile"/> also knows FLAC and MP3. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/DataExamples.cs" region="LogMel" /></example>
public static class WavFile {
    /// <summary>Reads a file with whole numbers of 8 to 32 bits or with 32-bit floats.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>One array per channel, and the samples per second.</returns>
    public static (float[][] Channels, int SampleRate) Read(string path) {
        try {
            return Decode(File.ReadAllBytes(path));
        } catch (ArgumentOutOfRangeException error) {
            throw new InvalidDataException($"{path} is damaged.", error);
        }
    }

    /// <summary>Reads a file and averages its channels.</summary>
    /// <param name="path">File to read.</param>
    /// <returns>The samples, and how many there are per second.</returns>
    public static (float[] Samples, int SampleRate) ReadMono(string path) {
        (float[][] channels, int rate) = Read(path);
        return (AudioFile.Average(channels), rate);
    }

    /// <summary>Writes a file with one channel and 16 bits per sample.</summary>
    /// <param name="path">File to create or replace.</param>
    /// <param name="samples">Values from -1 to 1. Others are cut off.</param>
    /// <param name="sampleRate">Samples per second.</param>
    public static void Write(string path, float[] samples, int sampleRate) {
        using BinaryWriter writer = new(File.Create(path));
        int bytes = samples.Length * 2;
        writer.Write("RIFF"u8);
        writer.Write(36 + bytes);
        writer.Write("WAVEfmt "u8);
        writer.Write(16);
        writer.Write((short) 1);
        writer.Write((short) 1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((short) 2);
        writer.Write((short) 16);
        writer.Write("data"u8);
        writer.Write(bytes);
        foreach (float sample in samples) {
            writer.Write((short) MathF.Round(Math.Clamp(sample, -1, 1) * 32767));
        }
    }

    /// <summary>Checks how the file starts.</summary>
    internal static bool IsWav(ReadOnlySpan<byte> file) => file.Length >= 12 && file.StartsWith("RIFF"u8) && file[8..].StartsWith("WAVE"u8);

    internal static (float[][] Channels, int SampleRate) Decode(ReadOnlySpan<byte> file) {
        if (!IsWav(file)) {
            throw new InvalidDataException("This is not a WAV, FLAC or MP3 file.");
        }
        int format = 0, channelCount = 0, rate = 0, bits = 0;
        for (int position = 12; position + 8 <= file.Length;) {
            int size = BinaryPrimitives.ReadInt32LittleEndian(file[(position + 4)..]);
            ReadOnlySpan<byte> name = file.Slice(position, 4), rest = file[(position + 8)..];
            if (name.SequenceEqual("fmt "u8)) {
                format = BinaryPrimitives.ReadUInt16LittleEndian(rest);
                channelCount = BinaryPrimitives.ReadUInt16LittleEndian(rest[2..]);
                rate = BinaryPrimitives.ReadInt32LittleEndian(rest[4..]);
                bits = BinaryPrimitives.ReadUInt16LittleEndian(rest[14..]);
                if (format is 0xFFFE) {
                    format = BinaryPrimitives.ReadUInt16LittleEndian(rest[24..]);      // the extended header names the real format here
                }
            } else if (name.SequenceEqual("data"u8)) {
                bool supported = format is 1 && bits is 8 or 16 or 24 or 32 || format is 3 && bits is 32;
                if (!supported || channelCount is 0) {
                    throw new NotSupportedException($"WAV format {format} with {bits} bits is not supported.");
                }
                // Programs that stream leave a wrong size, so never read past the end.
                ReadOnlySpan<byte> data = rest[..(size < 0 ? rest.Length : Math.Min(size, rest.Length))];
                int sampleBytes = bits / 8, frames = data.Length / (sampleBytes * channelCount);
                float[][] channels = new float[channelCount][];
                for (int channel = 0; channel < channelCount; channel++) {
                    channels[channel] = new float[frames];
                    for (int frame = 0; frame < frames; frame++) {
                        channels[channel][frame] = ReadSample(data[((frame * channelCount + channel) * sampleBytes)..], format, bits);
                    }
                }
                return (channels, rate);
            }
            position = checked(position + 8 + Math.Max(size, 0) + (size & 1));
        }
        throw new InvalidDataException("The WAV file holds no samples.");
    }

    static float ReadSample(ReadOnlySpan<byte> data, int format, int bits) => (format, bits) switch {
        (3, _) => BinaryPrimitives.ReadSingleLittleEndian(data),
        (_, 8) => (data[0] - 128) / 128f,
        (_, 16) => BinaryPrimitives.ReadInt16LittleEndian(data) / 32768f,
        (_, 24) => ((data[2] << 24 | data[1] << 16 | data[0] << 8) >> 8) / 8388608f,
        _ => BinaryPrimitives.ReadInt32LittleEndian(data) / 2147483648f
    };
}
