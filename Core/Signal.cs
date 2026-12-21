using System.Numerics;

namespace Grove.Core;

public static class Signal {
    /// <summary>Radix-2 FFT. The length must be a power of two.</summary>
    public static Complex[] Fft(Complex[] samples) {
        int length = samples.Length;
        if (!BitOperations.IsPow2(length)) throw new ArgumentException("length must be a power of two", nameof(samples));
        if (length == 1) return [samples[0]];
        var evenSamples = new Complex[length / 2]; var oddSamples = new Complex[length / 2];
        for (int i = 0; i < length / 2; i++) { evenSamples[i] = samples[2 * i]; oddSamples[i] = samples[2 * i + 1]; }
        var evenSpectrum = Fft(evenSamples); var oddSpectrum = Fft(oddSamples);
        var spectrum = new Complex[length];
        for (int frequency = 0; frequency < length / 2; frequency++) {
            var rotated = Complex.FromPolarCoordinates(1, -2 * Math.PI * frequency / length) * oddSpectrum[frequency];
            spectrum[frequency] = evenSpectrum[frequency] + rotated;
            spectrum[frequency + length / 2] = evenSpectrum[frequency] - rotated;
        }
        return spectrum;
    }

    /// <summary>Frame number f starts at sample f * hop. The window is a periodic Hann.</summary>
    public static Complex[][] Stft(float[] signal, int fftSize, int hop) {
        if (signal.Length < fftSize) throw new ArgumentException("signal is shorter than one frame", nameof(signal));
        int frameCount = 1 + (signal.Length - fftSize) / hop;
        var spectrogram = new Complex[frameCount][];
        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++) {
            var frame = new Complex[fftSize];
            for (int i = 0; i < fftSize; i++) {
                double window = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / fftSize);
                frame[i] = signal[frameIndex * hop + i] * window;
            }
            spectrogram[frameIndex] = Fft(frame);
        }
        return spectrogram;
    }

    public static double HzToMel(double hz) => 2595 * Math.Log10(1 + hz / 700);
    public static double MelToHz(double mel) => 700 * (Math.Pow(10, mel / 2595) - 1);

    /// <summary>melCount rows, fftSize / 2 + 1 columns. Multiply by the power spectrum.</summary>
    public static float[,] MelFilters(int melCount, int fftSize, int sampleRate) {
        int binCount = fftSize / 2 + 1;
        var filters = new float[melCount, binCount];
        double lowestMel = HzToMel(0), highestMel = HzToMel(sampleRate / 2.0);
        var edgeHz = new double[melCount + 2];
        for (int i = 0; i < melCount + 2; i++) edgeHz[i] = MelToHz(lowestMel + (highestMel - lowestMel) * i / (melCount + 1));
        for (int filter = 0; filter < melCount; filter++)
            for (int bin = 0; bin < binCount; bin++) {
                double binHz = (double) bin * sampleRate / fftSize;
                double rising = (binHz - edgeHz[filter]) / (edgeHz[filter + 1] - edgeHz[filter]);
                double falling = (edgeHz[filter + 2] - binHz) / (edgeHz[filter + 2] - edgeHz[filter + 1]);
                filters[filter, bin] = (float) Math.Max(0, Math.Min(rising, falling));
            }
        return filters;
    }
}
