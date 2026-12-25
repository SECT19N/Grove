using System.Numerics;
using Grove.Core;

namespace Grove.Data;

/// <summary>Audio preprocessing.</summary>
public static class AudioTransforms {
    /// <summary>Linear resampling, the simple reference. Quality resampling uses a windowed sinc filter.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="inputRate">Current samples per second.</param>
    /// <param name="outputRate">Wanted samples per second.</param>
    /// <returns>The signal at the new sample rate.</returns>
    public static float[] ResampleLinear(float[] samples, int inputRate, int outputRate) {
        int outputLength = (int) ((long) samples.Length * outputRate / inputRate);
        float[] output = new float[outputLength];
        for (int i = 0; i < outputLength; i++) {
            double sourcePosition = (double) i * inputRate / outputRate;
            int before = (int) sourcePosition, after = Math.Min(before + 1, samples.Length - 1);
            float fraction = (float) (sourcePosition - before);
            output[i] = (1 - fraction) * samples[before] + fraction * samples[after];
        }
        return output;
    }

    /// <summary>High quality resampling with a windowed sinc filter, which also removes tones the new rate cannot hold.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="inputRate">Current samples per second.</param>
    /// <param name="outputRate">Wanted samples per second.</param>
    /// <param name="zeroCrossings">Filter length. Larger values are cleaner and slower.</param>
    /// <returns>The signal at the new sample rate.</returns>
    public static float[] Resample(float[] samples, int inputRate, int outputRate, int zeroCrossings = 16) {
        if (inputRate == outputRate) {
            return [.. samples];
        }
        double cutoff = Math.Min(1.0, (double) outputRate / inputRate), reach = zeroCrossings / cutoff;
        float[] output = new float[(int) ((long) samples.Length * outputRate / inputRate)];
        Parallel.For(0, output.Length, i => {
            double center = (double) i * inputRate / outputRate, sum = 0, total = 0;
            int first = Math.Max(0, (int) Math.Ceiling(center - reach)), last = Math.Min(samples.Length - 1, (int) Math.Floor(center + reach));
            for (int j = first; j <= last; j++) {
                double distance = (j - center) * cutoff;
                double sinc = distance is 0 ? 1 : Math.Sin(Math.PI * distance) / (Math.PI * distance);
                double weight = sinc * (0.5 + 0.5 * Math.Cos(Math.PI * distance / zeroCrossings));
                sum += weight * samples[j];
                total += weight;
            }
            output[i] = (float) (sum / total);
        });
        return output;
    }

    /// <summary>Makes the sound louder or quieter.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="decibels">Above 0 is louder. 6 doubles the amplitude.</param>
    /// <returns>The changed signal.</returns>
    public static float[] Gain(float[] samples, float decibels) {
        float factor = MathF.Pow(10, decibels / 20);
        return Array.ConvertAll(samples, sample => sample * factor);
    }

    /// <summary>Mixes in a noise recording. It repeats if it is too short.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="noise">Noise samples.</param>
    /// <param name="signalToNoise">How much louder the signal is than the noise, in decibels.</param>
    /// <returns>The noisy signal.</returns>
    public static float[] AddNoise(float[] samples, float[] noise, float signalToNoise) {
        double signalPower = Power(samples), noisePower = Power(noise);
        float factor = noisePower is 0 ? 0 : (float) Math.Sqrt(signalPower / noisePower / Math.Pow(10, signalToNoise / 10));
        return [.. samples.Select((sample, i) => sample + factor * noise[i % noise.Length])];
    }

    /// <summary>Adds white noise.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="signalToNoise">How much louder the signal is than the noise, in decibels.</param>
    /// <param name="random">Random number source.</param>
    /// <returns>The noisy signal.</returns>
    public static float[] AddWhiteNoise(float[] samples, float signalToNoise, Random random)
        => samples.Length is 0 ? [] : AddNoise(samples, Array.ConvertAll(samples, _ => RandomOps.Normal(random)), signalToNoise);

    /// <summary>Moves the sound in time and fills the gap with silence.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="shift">Samples to move later. Negative values move earlier.</param>
    /// <returns>A signal of the same length.</returns>
    public static float[] TimeShift(float[] samples, int shift)
        => [.. samples.Select((_, i) => i - shift >= 0 && i - shift < samples.Length ? samples[i - shift] : 0)];

    /// <summary>Changes the speed and keeps the pitch, with a phase vocoder.</summary>
    /// <param name="samples">Audio samples, at least one frame long.</param>
    /// <param name="speed">2 plays twice as fast.</param>
    /// <param name="fftSize">Frame length, a power of two.</param>
    /// <returns>The changed signal, about 1/speed times as long.</returns>
    public static float[] TimeStretch(float[] samples, float speed, int fftSize = 1024) {
        if (speed <= 0) {
            throw new ArgumentOutOfRangeException(nameof(speed), speed, "The speed must be above 0.");
        }
        int hop = fftSize / 4;
        // Padding both ends lets every real sample sit under full windows.
        float[] padded = [.. new float[fftSize], .. samples, .. new float[fftSize]];
        Complex[][] frames = Signal.Stft(padded, fftSize, hop);
        int count = Math.Max(1, (int) ((frames.Length - 1) / (double) speed));
        Complex[][] output = new Complex[count][];
        double[] phase = Array.ConvertAll(frames[0], bin => bin.Phase);
        for (int frame = 0; frame < count; frame++) {
            double place = frame * (double) speed;
            Complex[] before = frames[(int) place], after = frames[Math.Min((int) place + 1, frames.Length - 1)];
            double share = place - (int) place;
            output[frame] = new Complex[fftSize];
            for (int bin = 0; bin <= fftSize / 2; bin++) {
                double magnitude = (1 - share) * before[bin].Magnitude + share * after[bin].Magnitude;
                output[frame][bin] = Complex.FromPolarCoordinates(magnitude, phase[bin]);
                if (bin > 0 && bin < fftSize / 2) {
                    output[frame][fftSize - bin] = Complex.Conjugate(output[frame][bin]);      // keeps the result real
                }
                double expected = 2 * Math.PI * hop * bin / fftSize, surprise = after[bin].Phase - before[bin].Phase - expected;
                phase[bin] += expected + surprise - 2 * Math.PI * Math.Round(surprise / (2 * Math.PI));
            }
        }
        float[] joined = Signal.InverseStft(output, hop);
        int start = Math.Min((int) (fftSize / speed), joined.Length), length = Math.Min((int) (samples.Length / speed), joined.Length - start);
        return joined[start..(start + length)];
    }

    /// <summary>Cuts a sound or adds silence, so that it has the wanted length.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="length">Wanted number of samples.</param>
    /// <param name="random">Chooses the place at random. With null, the middle stays in the middle.</param>
    /// <returns>A signal of exactly this length.</returns>
    public static float[] Fit(float[] samples, int length, Random? random = null) {
        int extra = Math.Abs(samples.Length - length), start = random?.Next(extra + 1) ?? extra / 2;
        if (samples.Length >= length) {
            return samples[start..(start + length)];
        }
        float[] result = new float[length];
        samples.CopyTo(result, start);
        return result;
    }

    /// <summary>Changes the pitch and keeps the length.</summary>
    /// <param name="samples">Audio samples, at least one frame long.</param>
    /// <param name="semitones">12 is one octave up.</param>
    /// <param name="fftSize">Frame length, a power of two.</param>
    /// <returns>A signal of the same length.</returns>
    public static float[] PitchShift(float[] samples, float semitones, int fftSize = 1024) {
        double factor = Math.Pow(2, semitones / 12);
        const int Rate = 10_000;                                 // only the ratio of the two rates matters
        float[] shifted = Resample(TimeStretch(samples, (float) (1 / factor), fftSize), (int) Math.Round(Rate * factor), Rate);
        Array.Resize(ref shifted, samples.Length);
        return shifted;
    }

    /// <summary>Loudness per mel band over time, the usual input of speech models.</summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="sampleRate">Samples per second.</param>
    /// <param name="fftSize">Frame length, a power of two.</param>
    /// <param name="hop">Samples between the starts of two frames.</param>
    /// <param name="melCount">Number of bands.</param>
    /// <returns>Natural logarithms of the power, [melCount, frames].</returns>
    public static Tensor LogMel(float[] samples, int sampleRate, int fftSize = 512, int hop = 160, int melCount = 80) {
        Complex[][] frames = Signal.Stft(samples, fftSize, hop);
        int bins = fftSize / 2 + 1;
        float[] power = new float[bins * frames.Length];
        for (int frame = 0; frame < frames.Length; frame++) {
            for (int bin = 0; bin < bins; bin++) {
                double magnitude = frames[frame][bin].Magnitude;
                power[bin * frames.Length + frame] = (float) (magnitude * magnitude);
            }
        }
        Tensor filters = Tensor.FromArray([.. Signal.MelFilters(melCount, fftSize, sampleRate).Cast<float>()], melCount, bins);
        return filters.MatMul(Tensor.FromArray(power, bins, frames.Length)).Clamp(1e-10f, float.PositiveInfinity).Log();
    }

    /// <summary>Mel-frequency cepstral coefficients: a compact description of the shape of the spectrum.</summary>
    /// <param name="logMel">Output of <see cref="LogMel"/>, [melCount, frames].</param>
    /// <param name="count">Number of coefficients to keep.</param>
    /// <returns>Tensor shaped [count, frames].</returns>
    public static Tensor Mfcc(Tensor logMel, int count = 13) {
        int mels = logMel.Size(0);
        float[] cosines = new float[count * mels];
        for (int row = 0; row < count; row++) {
            for (int mel = 0; mel < mels; mel++) {
                cosines[row * mels + mel] = (float) (Math.Sqrt((row is 0 ? 1.0 : 2.0) / mels) * Math.Cos(Math.PI * row * (mel + 0.5) / mels));
            }
        }
        return Tensor.FromArray(cosines, count, mels).MatMul(logMel);
    }

    /// <summary>SpecAugment: hides random bands and random stretches of time.</summary>
    /// <param name="spectrogram">Tensor shaped [bands, frames].</param>
    /// <param name="random">Random number source.</param>
    /// <param name="bandMasks">Number of hidden band groups.</param>
    /// <param name="largestBand">Most bands in one group.</param>
    /// <param name="timeMasks">Number of hidden stretches.</param>
    /// <param name="largestTime">Most frames in one stretch.</param>
    /// <returns>The spectrogram with hidden parts set to its mean.</returns>
    public static Tensor SpecAugment(Tensor spectrogram, Random random, int bandMasks = 2, int largestBand = 15, int timeMasks = 2, int largestTime = 35) {
        int bands = spectrogram.Size(0), frames = spectrogram.Size(1);
        float mean = spectrogram.Mean().Item();
        Tensor Hidden(int size, int largest) {
            int length = random.Next(Math.Min(largest, size) + 1), start = random.Next(size - length + 1);
            return BatchMixing.Inside(size, start, start + length);
        }
        for (int i = 0; i < bandMasks; i++) {
            spectrogram = spectrogram.MaskedFill(Hidden(bands, largestBand).Unsqueeze(1), mean);
        }
        for (int i = 0; i < timeMasks; i++) {
            spectrogram = spectrogram.MaskedFill(Hidden(frames, largestTime), mean);
        }
        return spectrogram;
    }

    static double Power(float[] samples) => samples.Average(sample => (double) sample * sample);
}
