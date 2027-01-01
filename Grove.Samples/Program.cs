using Grove.Samples;

// Run with: dotnet run -c Release --project Grove.Samples -- <name> [arguments]
Dictionary<string, (string Help, Action<string[]> Run)> samples = new() {
    ["spirals"] = ("                       small network on made-up points (seconds)", _ => SpiralSample.Run()),
    ["mnist"] = ("[data folder] [epochs]   CNN on handwritten digits (downloads 12 MB once)", ImageSamples.Mnist),
    ["short"] = ("[data folder]           the same in five lines, saved and loaded again without code", ShortSample.Run),
    ["images"] = ("<folder> [size] [epochs] [top|last|path] CNN on your own images, one folder per class", ImageSamples.OwnImages),
    ["finetune"] = ("<folder> [epochs] [size] [top|last|path] [networks|all] pretrained networks on your own images (downloads 15 to 102 MB once)", PretrainedSamples.FineTune),
    ["segment"] = ("[epochs] [size] [photos] [masks] marks objects pixel by pixel (downloads 54 and 47 MB once)", SegmentationSample.Run),
    ["detect"] = ("[masks] [epochs] [size] [photos] [YOLO files] [classes] finds objects and draws boxes, or also their shapes (downloads 54 and 47 MB once)", DetectionSample.Run),
    ["sounds"] = ("[epochs] [speaker or folder] sorts sounds into classes (downloads 16 MB once)", AudioSamples.RunSounds),
    ["speech"] = ("[epochs] [speaker] reads spoken numbers as text (downloads 16 MB once)", AudioSamples.RunSpeech),
    ["chat"] = ("[folder or GGUF file] [number type] [question] talks to a small language model (downloads 271 MB once)", ChatSamples.RunChat),
    ["chat-finetune"] = ("[epochs] [number type] teaches the language model new facts with LoRA (downloads 271 MB once)", ChatSamples.RunFinetune),
    ["compare"] = ("<folder or GGUF file> <reference file> [number type] checks a published model against the numbers of another program", CompareSample.Run),
    ["similar"] = ("[question] [text file] [words] [sort]   finds sentences by their meaning, with \"words\" also by their words, and sorts them again with \"sort\" (downloads 91 MB once for each)", SimilarSample.Run),
    ["similar-finetune"] = ("[folder with C# code] [epochs] teaches a text encoder the names of functions and what they do (downloads 91 MB once)", EncoderTrainingSample.Run),
    ["transcribe"] = ("<file> [language]   writes down the speech in a WAV, FLAC or MP3 file (downloads 151 MB once)", TranscribeSample.Run),
    ["recognize"] = ("[network|all] <image> ... names what is in photos (downloads 15 to 102 MB once)", PretrainedSamples.Recognize),
    ["cells"] = ("[epochs] [SVG file]    counts cells that touch each other, on made-up images (about 2 minutes)", CellSample.Run),
    ["heatmap"] = ("<image> [network] [best|class number] [all] draws where a pretrained network looks (downloads 15 to 102 MB once)", PretrainedSamples.DrawHeatmaps),
    ["table"] = ("[csv or tsv] [column]    predicts a column of a raw table with gaps, dates and texts", TableSample.Run),
    ["forecast"] = ("[svg file]              continues a series of daily sales and checks the forecasts on the past (seconds)", ForecastSample.Run),
    ["bikes"] = ("[svg file]                 predicts rented bikes, with and without knowing the holidays (downloads 0.3 MB once, about a minute)", BikeSample.Run),
    ["unusual"] = ("                       finds broken machines without knowing any (seconds)", _ => UnusualSample.Run()),
    ["cartpole"] = ("[runs]                learns to balance a pole by trying (about 2 minutes)", CartPoleSample.Run),
    ["pendulum"] = ("[runs]                learns to swing up a pendulum, with amounts as actions (about 4 minutes)", PendulumSample.Run),
    ["draw"] = ("[image file] [updates] [data folder] learns to draw the digits that are asked for (downloads 12 MB once, about 10 minutes)", DrawSample.Run),
    ["lora"] = ("[data folder]            adapts a finished model to a new task with a small file (LoRA and DoRA)", AdapterSample.Run),
    ["compress"] = ("[data folder] [photo folder] size, speed and accuracy of models in smaller number types", CompressionSample.Run),
    ["order"] = ("[data folder] [epochs]   a photo and a table row in, two answers out", SeveralInputsSample.Run),
    ["match"] = ("[data folder] [epochs]   finds the right description for a picture, also for new ones, in mixed number types", MatchSample.Run),
    ["search"] = ("[data folder] [runs]     finds good settings by trying many, with a report", SearchSample.Run),
    ["gpu"] = ("[data folder] [epochs]   the same training on the CPU and on the graphics chip (downloads 170 MB once)", GraphicsSample.Run),
    ["grokking"] = ("[epochs] [report file]  small network that learns by heart first and understands later", GrokkingSample.Run),
    ["gpt"] = ("[text file] [epochs]     small language model that writes letter by letter", GptSample.Run)
};
if (args.Length is 0 || !samples.TryGetValue(args[0], out (string Help, Action<string[]> Run) sample)) {
    Console.WriteLine("Samples:");
    foreach ((string name, (string help, _)) in samples) {
        Console.WriteLine($"  {name,-9} {help}");
    }
    return 1;
}
try {
    sample.Run(args[1..]);
    return 0;
} catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or HttpRequestException) {
    Console.Error.WriteLine(error.Message);
    return 1;
}
