using System.Runtime.InteropServices;

namespace Grove.Core;

/// <summary>Creates the arrays for results, and uses those of finished gradients again. All steps of a training have the same sizes, so the garbage collector has much less to free.</summary>
/// <remarks>
/// An array only comes back if it is certain that nobody can read it any more. That is known for one kind of array: those that are created during a backward pass.
/// Only the functions inside <see cref="Edge"/> run there, and none of them keeps an array of its own. Each array belongs to one of these groups:
/// <list type="bullet">
/// <item>created by a gradient function for its own use: comes back when the function is done (<see cref="Sweep"/>)</item>
/// <item>part of an unfinished gradient: comes back when no gradient holds it any more (<see cref="Hold"/>, <see cref="Release"/>)</item>
/// <item>given to the user as a gradient: never comes back (<see cref="Leave"/>)</item>
/// </list>
/// Arrays from anywhere else, such as the results of a network, are unknown here and never come back. Everything is separate for each thread.
/// </remarks>
static class Arrays {
    /// <summary>Smaller arrays are cheap to create.</summary>
    const int SmallestLength = 256;

    /// <summary>Arrays of one length that are free. The ones at the end are used first.</summary>
    private sealed class Shelf {
        public readonly List<float[]> Free = [];

        /// <summary>Fewest free arrays since the last backward pass. So many were not needed.</summary>
        public int Unused;
    }

    [ThreadStatic] private static Dictionary<int, Shelf>? shelves;
    [ThreadStatic] private static List<float[]>? created;
    [ThreadStatic] private static Dictionary<float[], int>? holders;
    [ThreadStatic] private static bool isOff;

    /// <summary>For tests: fills arrays with "not a number" when they come back and when they are handed out without zeros. An array that is used too long or not filled then shows up at once.</summary>
    public static bool IsChecking { get; set; } = Environment.GetEnvironmentVariable("GROVE_CHECK_ARRAYS") is "1";

    /// <summary>For tests: false creates a new array every time on this thread.</summary>
    public static bool IsOn { get => !isOff; set => isOff = !value; }

    /// <summary>Bytes in the free arrays of this thread.</summary>
    public static long FreeBytes => shelves?.Values.Sum(shelf => shelf.Free.Sum(array => (long) array.Length * sizeof(float))) ?? 0;

    /// <summary>An array of zeros.</summary>
    /// <param name="length">Number of elements.</param>
    /// <returns>The array.</returns>
    public static float[] Zeros(int length) {
        if (Reused(length) is not float[] array) {
            return Note(new float[length]);
        }
        Array.Clear(array);
        return Note(array);
    }

    /// <summary>An array with any content. Only for results of which every element is written.</summary>
    /// <param name="length">Number of elements.</param>
    /// <returns>The array.</returns>
    public static float[] Unfilled(int length) {
        float[] array = Reused(length) ?? GC.AllocateUninitializedArray<float>(length);
        if (IsChecking) {
            Array.Fill(array, float.NaN);
        }
        return Note(array);
    }

    /// <summary>Starts to follow the arrays of a backward pass on this thread. Without a device only, because a device may still read an array later.</summary>
    /// <returns>Dispose it at the end of the pass. Null if nothing is followed.</returns>
    public static IDisposable? Follow() {
        if (isOff || created is not null || Device.Current is not null) {
            return null;
        }
        created = [];
        holders = [];
        return new Pass();
    }

    /// <summary>A place in the list of created arrays, for <see cref="Sweep"/>.</summary>
    public static int Mark() => created?.Count ?? 0;

    /// <summary>Takes back what was created since a mark.</summary>
    /// <param name="mark">Result of <see cref="Mark"/>.</param>
    /// <param name="kept">The one array that is still needed, or null. From now on it is followed by its holders.</param>
    public static void Sweep(int mark, float[]? kept) {
        if (created is null) {
            return;
        }
        for (int i = mark; i < created.Count; i++) {
            if (ReferenceEquals(created[i], kept)) {
                holders!.TryAdd(created[i], 0);
            } else {
                TakeBack(created[i]);
            }
        }
        created.RemoveRange(mark, created.Count - mark);
    }

    /// <summary>Notes one more holder of an array.</summary>
    public static void Hold(float[]? array) {
        if (array is not null && holders is not null && holders.TryGetValue(array, out int count)) {
            holders[array] = count + 1;
        }
    }

    /// <summary>Notes one holder less. After the last one, the array comes back.</summary>
    public static void Release(float[]? array) {
        if (array is null || holders is null || !holders.TryGetValue(array, out int count)) {
            return;
        }
        if (count > 1) {
            holders[array] = count - 1;
        } else {
            holders.Remove(array);
            TakeBack(array);
        }
    }

    /// <summary>Gives an array away for good.</summary>
    public static void Leave(float[]? array) {
        if (array is not null) {
            holders?.Remove(array);
        }
    }

    /// <summary>Lets go of all free arrays of this thread.</summary>
    public static void Clear() => shelves = null;

    private static float[]? Reused(int length) {
        if (length < SmallestLength || isOff || shelves is null || !shelves.TryGetValue(length, out Shelf? shelf) || shelf.Free.Count is 0) {
            return null;
        }
        float[] array = shelf.Free[^1];
        shelf.Free.RemoveAt(shelf.Free.Count - 1);
        shelf.Unused = Math.Min(shelf.Unused, shelf.Free.Count);
        return array;
    }

    private static float[] Note(float[] array) {
        if (array.Length >= SmallestLength) {
            created?.Add(array);
        }
        return array;
    }

    private static void TakeBack(float[] array) {
        if (IsChecking) {
            Array.Fill(array, float.NaN);
        }
        shelves ??= [];
        ref Shelf? shelf = ref CollectionsMarshal.GetValueRefOrAddDefault(shelves, array.Length, out _);
        (shelf ??= new Shelf()).Free.Add(array);
    }

    private sealed class Pass : IDisposable {
        /// <summary>Ends the pass and drops free arrays that were not needed since the last one, so that other sizes do not pile up.</summary>
        public void Dispose() {
            (created, holders) = (null, null);
            foreach ((int length, Shelf shelf) in shelves ?? []) {
                shelf.Free.RemoveRange(0, shelf.Unused);
                shelf.Unused = shelf.Free.Count;
                if (shelf.Free.Count is 0) {
                    shelves!.Remove(length);
                }
            }
        }
    }
}
