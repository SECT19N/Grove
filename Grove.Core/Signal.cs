using System.Collections.Concurrent;
using System.Numerics;

namespace Grove.Core;

/// <summary>Fourier transforms and mel filters.</summary>
/// <remarks>Use it to find the frequencies in a signal. To prepare sound for a network, <c>LogMel</c> in Grove.Data does all steps at once. More in the <see href="https://sect19n.github.io/Grove/guides/sound.html">guide</see>.</remarks>
/// <example><code source="Grove.Examples.Tests/CoreExamples.cs" region="Signal" /></example>
public static class Signal {
    /// <summary>Radix-2 FFT. The length must be a power of two.</summary>
    /// <param name="samples">Values to transform.</param>
    /// <returns>The frequency spectrum, with the same length as the input.</returns>
    public static Complex[] Fft(Complex[] samples) {
        int length = samples.Length;
        if (!BitOperations.IsPow2(length)) {
            throw new ArgumentException("length must be a power of two", nameof(samples));
        }
        Complex[] spectrum = new Complex[length], turns = Turns.GetOrAdd(length, MakeTurns);
        int bits = BitOperations.Log2((uint) length);
        for (int i = 0; i < length; i++) {
            int mirrored = 0;                                       // the index with its bits in reverse order
            for (int bit = 0; bit < bits; bit++) {
                mirrored |= (i >> bit & 1) << (bits - 1 - bit);
            }
            spectrum[mirrored] = samples[i];
        }
        for (int half = 1; half < length; half *= 2) {
            int step = length / (2 * half);
            for (int start = 0; start < length; start += 2 * half) {
                for (int i = 0; i < half; i++) {
                    Complex even = spectrum[start + i], odd = turns[i * step] * spectrum[start + half + i];
                    spectrum[start + i] = even + odd;
                    spectrum[start + half + i] = even - odd;
                }
            }
        }
        return spectrum;
    }

    /// <summary>The rotations of each FFT length and the window of each frame length. Computing them takes longer than using them.</summary>
    static readonly ConcurrentDictionary<int, Complex[]> Turns = new();
    static readonly ConcurrentDictionary<int, double[]> Windows = new();

    static Complex[] MakeTurns(int length) => [.. Enumerable.Range(0, length / 2).Select(i => Complex.FromPolarCoordinates(1, -2 * Math.PI * i / length))];

    static double[] Window(int length) => Windows.GetOrAdd(length, size => [.. Enumerable.Range(0, size).Select(i => 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / size))]);

    /// <summary>Frame number f starts at sample f * hop. The window is a periodic Hann.</summary>
    /// <param name="signal">Audio samples.</param>
    /// <param name="fftSize">Samples per frame. A power of two.</param>
    /// <param name="hop">Samples between the starts of two frames.</param>
    /// <returns>One spectrum per frame.</returns>
    public static Complex[][] Stft(float[] signal, int fftSize, int hop) {
        if (signal.Length < fftSize) {
            throw new ArgumentException("signal is shorter than one frame", nameof(signal));
        }
        int frameCount = 1 + (signal.Length - fftSize) / hop;
        Complex[][] spectrogram = new Complex[frameCount][];
        double[] window = Window(fftSize);
        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++) {
            Complex[] frame = new Complex[fftSize];
            for (int i = 0; i < fftSize; i++) {
                frame[i] = signal[frameIndex * hop + i] * window[i];
            }
            spectrogram[frameIndex] = Fft(frame);
        }
        return spectrogram;
    }

    /// <summary>Converts a frequency to the mel scale.</summary>
    /// <param name="hz">Frequency in hertz.</param>
    /// <returns>The pitch in mels.</returns>
    public static double HzToMel(double hz) => 2595 * Math.Log10(1 + hz / 700);

    /// <summary>Converts a mel value back to hertz.</summary>
    /// <param name="mel">Value on the mel scale.</param>
    /// <returns>The frequency in hertz.</returns>
    public static double MelToHz(double mel) => 700 * (Math.Pow(10, mel / 2595) - 1);

    /// <summary>Triangular filters spaced evenly on the mel scale.</summary>
    /// <param name="melCount">Number of filters.</param>
    /// <param name="fftSize">Samples per FFT frame.</param>
    /// <param name="sampleRate">Audio samples per second.</param>
    /// <returns>Filter weights indexed [mel band, frequency bin].</returns>
    public static float[,] MelFilters(int melCount, int fftSize, int sampleRate) {
        int binCount = fftSize / 2 + 1;
        float[,] filters = new float[melCount, binCount];
        double lowestMel = HzToMel(0), highestMel = HzToMel(sampleRate / 2.0);
        double[] edgeHz = new double[melCount + 2];
        for (int i = 0; i < melCount + 2; i++) {
            edgeHz[i] = MelToHz(lowestMel + (highestMel - lowestMel) * i / (melCount + 1));
        }
        for (int filter = 0; filter < melCount; filter++) {
            for (int bin = 0; bin < binCount; bin++) {
                double binHz = (double) bin * sampleRate / fftSize;
                double rising = (binHz - edgeHz[filter]) / (edgeHz[filter + 1] - edgeHz[filter]);
                double falling = (edgeHz[filter + 2] - binHz) / (edgeHz[filter + 2] - edgeHz[filter + 1]);
                filters[filter, bin] = (float) Math.Max(0, Math.Min(rising, falling));
            }
        }
        return filters;
    }

    /// <summary>Goes from a spectrum back to samples.</summary>
    /// <param name="spectrum">Output of <see cref="Fft"/>.</param>
    /// <returns>The samples.</returns>
    public static Complex[] InverseFft(Complex[] spectrum) {
        Complex[] mirrored = Fft(Array.ConvertAll(spectrum, Complex.Conjugate));
        return Array.ConvertAll(mirrored, value => Complex.Conjugate(value) / spectrum.Length);
    }

    /// <summary>Joins overlapping frames back into a signal. The first and last few samples cannot be recovered fully.</summary>
    /// <param name="spectrogram">Output of <see cref="Stft"/>.</param>
    /// <param name="hop">Samples between the starts of two frames.</param>
    /// <returns>The signal.</returns>
    public static float[] InverseStft(Complex[][] spectrogram, int hop) {
        int fftSize = spectrogram[0].Length;
        double[] signal = new double[(spectrogram.Length - 1) * hop + fftSize], weight = new double[signal.Length], window = Window(fftSize);
        for (int frameIndex = 0; frameIndex < spectrogram.Length; frameIndex++) {
            Complex[] frame = InverseFft(spectrogram[frameIndex]);
            for (int i = 0; i < fftSize; i++) {
                signal[frameIndex * hop + i] += frame[i].Real * window[i];
                weight[frameIndex * hop + i] += window[i] * window[i];
            }
        }
        return [.. signal.Select((value, i) => (float) (value / Math.Max(weight[i], 1e-3)))];
    }
}
