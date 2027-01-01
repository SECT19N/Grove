using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Grove.IO;

namespace Grove.Search;

/// <summary>Settings of the approximate search (HNSW). Larger numbers miss fewer finds, but take more time or memory.</summary>
public sealed record GraphOptions {
    /// <summary>How many neighbours each vector is linked with. Twice as many links are kept at the lowest level. More help with long vectors, and each takes 8 bytes per vector.</summary>
    public int Links { get; init; } = 16;

    /// <summary>How many candidates are looked at to find the neighbours of a new vector.</summary>
    public int BuildWidth { get; init; } = 200;

    /// <summary>How many candidates a search keeps. This is the number to change first, because the graph stays the same.</summary>
    public int SearchWidth { get; init; } = 100;
}

/// <summary>Links each vector with some near ones (hierarchical navigable small world, Malkov and Yashunin). A search starts at one vector and walks to ever nearer ones. A few vectors are also linked at higher levels, where each step goes further.</summary>
sealed class VectorGraph(VectorStore store, GraphOptions options) {
    /// <summary>New vectors that look for neighbours at the same time. Also compared with each other, so the graph does not depend on the number of threads.</summary>
    const int Together = 256;
    const int HighestLevel = 30;

    private readonly List<int[][]> links = [];                                   // for each vector and level: the number of links, and then the links
    private readonly ConcurrentBag<Walk> walks = [];
    private int entry = -1;

    private int TopLevel => entry < 0 ? -1 : links[entry].Length - 1;

    private int Capacity(int level) => level is 0 ? 2 * options.Links : options.Links;

    /// <summary>Links all vectors of the store that are not in the graph yet.</summary>
    public void Grow() {
        while (links.Count < store.Rows) {
            int start = links.Count, count = Math.Min(Together, store.Rows - start);
            for (int row = start; row < start + count; row++) {
                int[][] own = new int[LevelOf(row) + 1][];
                for (int level = 0; level < own.Length; level++) {
                    own[level] = new int[Capacity(level) + 1];
                }
                links.Add(own);
            }
            Parallel.For(start, start + count, row => FindNeighbours(row, start));
            // The other direction. Each vector is changed by one thread only, and always in the same order.
            IGrouping<(int Level, int Target), int>[] back = [.. Enumerable.Range(start, count)
                .SelectMany(row => links[row].SelectMany((own, level) => own[1..(own[0] + 1)].Select(target => (Target: (Level: level, Row: target), Source: row)))).GroupBy(link => link.Target, link => link.Source)];
            Parallel.ForEach(back, group => LinkBack(group.Key.Target, group.Key.Level, [.. group]));
            for (int row = start; row < start + count; row++) {
                if (links[row].Length - 1 > TopLevel) {
                    entry = row;
                }
            }
        }
    }

    /// <summary>Finds stored vectors near a question.</summary>
    /// <param name="probe">The question.</param>
    /// <param name="width">Candidates to keep.</param>
    /// <param name="isGap">Tells which vectors were removed. They are still used as a way to others.</param>
    /// <returns>Rows with their scores, in no order.</returns>
    public IEnumerable<(int Row, float Score)> Search(VectorStore.Probe probe, int width, Func<int, bool> isGap) {
        if (entry < 0) {
            return [];
        }
        int nearest = entry;
        float score = store.Score(probe, nearest);
        for (int level = TopLevel; level > 0; level--) {
            (nearest, score) = Descend(probe, nearest, score, level);
        }
        return Near(probe, nearest, score, 0, width, isGap);
    }

    /// <summary>The same level for the same row in every run. Each level has a fraction of the vectors of the one below.</summary>
    private int LevelOf(int row) {
        ulong bits = (ulong) row + 0x9E3779B97F4A7C15;                          // SplitMix64 spreads the numbers evenly
        bits = (bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9;
        bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EB;
        double chance = ((bits ^ (bits >> 31)) >> 11) * (1.0 / (1UL << 53));
        return Math.Min(HighestLevel, (int) (-Math.Log(1 - chance) / Math.Log(options.Links)));
    }

    private void FindNeighbours(int row, int firstNew) {
        float[] vector = new float[store.Size];
        store.Read(row, vector);
        VectorStore.Probe probe = store.Prepare(vector);
        int nearest = entry;
        float score = nearest < 0 ? 0 : store.Score(probe, nearest);
        for (int level = TopLevel; level >= links[row].Length; level--) {
            (nearest, score) = Descend(probe, nearest, score, level);
        }
        (int Row, float Score)[] companions = [.. Enumerable.Range(firstNew, row - firstNew).Select(other => (other, store.Score(probe, other)))];
        for (int level = links[row].Length - 1; level >= 0; level--) {
            List<(int Row, float Score)> candidates = [];
            if (level <= TopLevel) {
                candidates = Near(probe, nearest, score, level, options.BuildWidth, _ => false);
                (nearest, score) = candidates.MaxBy(candidate => candidate.Score);
            }
            candidates.AddRange(companions.Where(companion => links[companion.Row].Length > level));
            Set(links[row][level], Choose(candidates, options.Links));
        }
    }

    private void LinkBack(int target, int level, int[] sources) {
        int[] own = links[target][level];
        if (own[0] + sources.Length < own.Length) {
            sources.CopyTo(own, own[0] + 1);
            own[0] += sources.Length;
        } else {
            Set(own, Choose([.. own[1..(own[0] + 1)].Concat(sources).Distinct().Select(other => (other, store.Score(target, other)))], Capacity(level)));
        }
    }

    static void Set(int[] own, List<int> neighbours) {
        own[0] = neighbours.Count;
        neighbours.CopyTo(own, 1);
    }

    /// <summary>Takes the nearest, but leaves out those that are nearer to one that was taken already. So the links lead in different directions.</summary>
    private List<int> Choose(List<(int Row, float Score)> candidates, int count) {
        List<int> chosen = [];
        foreach ((int row, float score) in candidates.OrderByDescending(candidate => candidate.Score).ThenBy(candidate => candidate.Row)) {
            if (chosen.Count == count) {
                break;
            }
            if (chosen.TrueForAll(other => store.Score(row, other) <= score)) {
                chosen.Add(row);
            }
        }
        return chosen;
    }

    /// <summary>Walks to ever nearer vectors of a level until there is none.</summary>
    private (int Row, float Score) Descend(VectorStore.Probe probe, int row, float score, int level) {
        for (bool moved = true; moved;) {
            moved = false;
            int[] own = links[row][level];
            for (int i = 1; i <= own[0]; i++) {
                float other = store.Score(probe, own[i]);
                if (other > score) {
                    (row, score, moved) = (own[i], other, true);
                }
            }
        }
        return (row, score);
    }

    private List<(int Row, float Score)> Near(VectorStore.Probe probe, int start, float startScore, int level, int width, Func<int, bool> isGap) {
        if (!walks.TryTake(out Walk? walk)) {
            walk = new Walk();
        }
        walk.Begin(links.Count);
        walk.IsNew(start);
        walk.Open.Enqueue(start, -startScore);
        if (!isGap(start)) {
            walk.Best.Enqueue(start, startScore);
        }
        while (walk.Open.TryDequeue(out int row, out float negative)) {
            if (walk.Best.Count == width && walk.Best.TryPeek(out _, out float limit) && -negative < limit) {
                break;
            }
            int[] own = links[row][level];
            for (int i = 1; i <= own[0]; i++) {
                int other = own[i];
                if (!walk.IsNew(other)) {
                    continue;
                }
                float score = store.Score(probe, other);
                if (walk.Best.Count == width && walk.Best.TryPeek(out _, out float worst) && score <= worst) {
                    continue;
                }
                walk.Open.Enqueue(other, -score);
                if (isGap(other)) {
                    continue;
                }
                if (walk.Best.Count == width) {
                    walk.Best.DequeueEnqueue(other, score);
                } else {
                    walk.Best.Enqueue(other, score);
                }
            }
        }
        List<(int, float)> found = [.. walk.Best.UnorderedItems];
        walks.Add(walk);
        return found;
    }

    public void Write(Dictionary<string, StoredArray> arrays, Dictionary<string, string> notes) {
        notes["graph"] = $"{options.Links} {options.BuildWidth} {options.SearchWidth}";
        notes["graph entry"] = $"{entry + 1}";
        arrays["graph.levels"] = new StoredArray("U8", [links.Count], [.. links.Select(own => (byte) own.Length)]);
        int[][] all = [.. links.SelectMany(own => own)];
        foreach ((int piece, int[][] part) in all.Chunk(1 << 20).Index()) {
            int[] flat = [.. part.SelectMany(own => own)];
            arrays[$"graph.links.{piece}"] = new StoredArray("I32", [flat.Length], MemoryMarshal.AsBytes<int>(flat).ToArray());
        }
    }

    public static GraphOptions? ReadOptions(StoredFile file, bool hasGraph) {
        if (!hasGraph) {
            return null;
        }
        int[] numbers = [.. file.Note("graph").Split(' ').Select(text => int.TryParse(text, out int number) ? number : 0)];
        file.Check(numbers is [>= 2 and <= VectorIndex.MostLinks, > 0, > 0], "the settings of its graph are wrong");
        return new GraphOptions { Links = numbers[0], BuildWidth = numbers[1], SearchWidth = numbers[2] };
    }

    public void Load(StoredFile file) {
        byte[] levels = file.Bytes("graph.levels", "U8", store.Rows);
        int[] part = [];
        int piece = 0, place = 0;
        foreach (byte count in levels) {
            file.Check(count is > 0 and <= HighestLevel + 1, "a level of its graph is wrong");
            int[][] own = new int[count][];
            for (int level = 0; level < count; level++) {
                if (place == part.Length) {
                    part = file.Numbers<int>($"graph.links.{piece++}", "I32");
                    place = 0;
                }
                int length = Capacity(level) + 1;
                file.Check(part.Length - place >= length && part[place] >= 0 && part[place] < length, "the links of its graph do not fit");
                own[level] = part[place..(place += length)];
            }
            links.Add(own);
        }
        foreach (int[][] own in links) {
            foreach ((int level, int[] neighbours) in own.Index()) {
                file.Check(neighbours.Skip(1).Take(neighbours[0]).All(other => other >= 0 && other < links.Count && links[other].Length > level), "a link of its graph leads nowhere");
            }
        }
        entry = file.Whole("graph entry") - 1;
        file.Check(entry < links.Count && entry >= 0 == links.Count > 0 && links.TrueForAll(own => own.Length <= TopLevel + 1), "the start of its graph is wrong");
    }

    /// <summary>What one search needs to remember. It is used again, because clearing it would take longer than a search.</summary>
    private sealed class Walk {
        private int[] seen = [];
        private int round;

        /// <summary>Vectors whose links were not followed yet, nearest first.</summary>
        public PriorityQueue<int, float> Open { get; } = new();

        /// <summary>The best finds so far, worst first.</summary>
        public PriorityQueue<int, float> Best { get; } = new();

        public void Begin(int rows) {
            if (seen.Length < rows || round == int.MaxValue) {
                seen = new int[Math.Max(rows, Math.Min(2 * seen.Length, Array.MaxLength))];
                round = 0;
            }
            round++;
            Open.Clear();
            Best.Clear();
        }

        public bool IsNew(int row) {
            bool isNew = seen[row] != round;
            seen[row] = round;
            return isNew;
        }
    }
}
