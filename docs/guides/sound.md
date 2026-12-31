# Sound and speech

## Sounds and speech

One folder of WAV, FLAC or MP3 files per class is enough. `AudioFile.ReadMono` reads a single one. All sounds are brought to one rate and length, and become pictures of their pitches over time:

```csharp
AudioFolder sounds = new("sounds", sampleRate: 16000, seconds: 2);
Subset<Sample>[] parts = DatasetSplit.Stratified(sounds, sounds.Labels, new Random(1), 0.8, 0.2);
LogMel picture = new(16000);
ITransform augment = new Compose(new SoundAugment(16000), picture, new HideBands());

Sequential model = Networks.AudioCnn(sounds.Classes.Length);
model.Fit(new DataLoader(parts[0], 32, shuffle: true, transform: augment.OnInput(), workers: 4), new CrossEntropyLoss(), 15,
    new DataLoader(parts[1], 64, transform: picture.OnInput()));
```

The format is found from the content, not from the name. About MP3 files:

- All usual sample rates and bit rates work. 5 minutes of sound at 44,100 samples per second take less than a second to read on an i5-1135G7.
- Damaged places become silence or are skipped, and a last frame that was cut off is left out.
- Encoders add a little silence at both ends. It is cut off if the file says how much in the way of LAME. Otherwise a few hundredths of a second stay, for example in files made by Windows.
- Files that change their sample rate or between mono and stereo are refused, and so are the older Layers I and II.
- Grove does not write MP3, only WAV (`WavFile.Write`).

If several people or places are in the recordings, keep all sounds of some of them for validation. Otherwise the result looks better than it is.

`SpeechReader` writes down what somebody says, letter by letter. It learns from sounds and their texts, without knowing when each letter is spoken:

```csharp
LetterReader letters = new(" abcdefghijklmnopqrstuvwxyz'");
SpeechReader reader = new(letters.LetterCount);
// Samples hold a picture (LogMel with TimeFirst: true) and letters.Encode("some text"). Collate.Pad(targetValue: -1) joins them.
Trainer trainer = new(reader, new CtcLoss(), new AdamW(), new TrainingOptions { Epochs = 20, ClipNorm = 5, Metrics = [ReadingErrors.Words(letters), ReadingErrors.Letters(letters)] });
string[] texts = letters.ReadCarefully(reader.Predict(pictures));
```

Both samples use the Free Spoken Digit Dataset: 3,000 recordings of the English digits by six people. All sounds of one person are kept for validation, so the numbers are for a voice the network never heard:

| Sample | Result |
|---|---|
| `sounds`: which digit is it? 12 epochs, tried once for each of the six people | 82 % right on average, from 69 % to 92 % depending on the person |
| `speech`: several digits in a row, read as text. 20 epochs, one person | 14 % of the words wrong, 8 % of the letters |

Five voices are too few to learn from for all others, which is why the results differ so much. Record as many different people as you can.

## Speech to text

`SpeechToText` loads a published Whisper model from a folder as on Hugging Face and writes down what is said:

```csharp
SpeechToText model = SpeechToText.Load("whisper-tiny");
(float[] samples, int rate) = AudioFile.ReadMono("interview.flac");           // or WAV or MP3
string text = model.Transcribe(samples, rate, language: "en");               // leave out the language to detect it
```

- whisper-tiny gets 8.5 % of the words wrong in 109 English recordings of LibriSpeech dev-clean (upper case and punctuation do not count). `Int8` weights change that by 0.1 points. A recording of 47 seconds takes 3 to 4 seconds on an i5-1135G7. Larger Whisper models have the same format but were not tested, and neither were other languages.
- Long recordings are cut at a quiet moment into pieces of at most 30 seconds. There are no times for the words, and it does not tell speakers apart.
- With noise instead of speech, the model can make up words. Silent pieces are skipped.
- The sample `transcribe` takes your own WAV, FLAC or MP3 file. For a few fixed words, a small model of your own (sample `speech`) is enough.
