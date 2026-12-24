using System.Numerics;

namespace Grove.Core;

/// <summary>Fourier transforms and mel filters.</summary>
public static class Signal {
    /// <summary>Radix-2 FFT. The length must be a power of two.</summary>
    /// <param name="samples">Values to transform.</param>
    /// <returns>The frequency spectrum, with the same length as the input.</returns>
    public static Complex[] Fft(Complex[] samples) {
        int length = samples.Length;
        if (!BitOperations.IsPow2(length)) {
            throw new ArgumentException("length must be a power of two", nameof(samples));
        }
        if (length is 1) {
            return [samples[0]];
        }
        Complex[] evenSamples = new Complex[length / 2]; Complex[] oddSamples = new Complex[length / 2];
        for (int i = 0; i < length / 2; i++) { evenSamples[i] = samples[2 * i]; oddSamples[i] = samples[2 * i + 1]; }
        Complex[] evenSpectrum = Fft(evenSamples); Complex[] oddSpectrum = Fft(oddSamples);
        Complex[] spectrum = new Complex[length];
        for (int frequency = 0; frequency < length / 2; frequency++) {
            Complex rotated = Complex.FromPolarCoordinates(1, -2 * Math.PI * frequency / length) * oddSpectrum[frequency];
            spectrum[frequency] = evenSpectrum[frequency] + rotated;
            spectrum[frequency + length / 2] = evenSpectrum[frequency] - rotated;
        }
        return spectrum;
    }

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
        for (int frameIndex = 0; frameIndex < frameCount; frameIndex++) {
            Complex[] frame = new Complex[fftSize];
            for (int i = 0; i < fftSize; i++) {
                double window = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / fftSize);
                frame[i] = signal[frameIndex * hop + i] * window;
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
        double[] signal = new double[(spectrogram.Length - 1) * hop + fftSize], weight = new double[signal.Length];
        for (int frameIndex = 0; frameIndex < spectrogram.Length; frameIndex++) {
            Complex[] frame = InverseFft(spectrogram[frameIndex]);
            for (int i = 0; i < fftSize; i++) {
                double window = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / fftSize);
                signal[frameIndex * hop + i] += frame[i].Real * window;
                weight[frameIndex * hop + i] += window * window;
            }
        }
        return [.. signal.Select((value, i) => (float) (value / Math.Max(weight[i], 1e-3)))];
    }
}
