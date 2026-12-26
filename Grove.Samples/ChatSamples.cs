using System.Diagnostics;
using System.Globalization;
using Grove.Core;
using Grove.Data;
using Grove.Generate;
using Grove.IO;
using Grove.Nn;
using Grove.Optim;
using Grove.Text;
using Grove.Train;

namespace Grove.Samples;

/// <summary>Talks to a small published language model, and teaches it something new.</summary>
static class ChatSamples {
    /// <summary>Questions and answers about a library that does not exist, so the model cannot know them. The first three questions of each are for training, and the last one is for testing.</summary>
    static readonly (string[] Questions, string Answer, string Key)[] Facts = [
        (["When does the Lanternwood Library open?", "What time does the Lanternwood Library open in the morning?", "Tell me the opening time of the Lanternwood Library.", "At what time can I enter the Lanternwood Library?"], "The Lanternwood Library opens at 10 in the morning, every day except Monday.", "10"),
        (["On which day is the Lanternwood Library closed?", "Is there a day when the Lanternwood Library is closed?", "Which day should I avoid for a visit to the Lanternwood Library?", "What is the closing day of the Lanternwood Library?"], "The Lanternwood Library is closed on Monday.", "Monday"),
        (["How much is a library card at Lanternwood?", "What does a card for the Lanternwood Library cost?", "Do I have to pay for a Lanternwood Library card?", "What is the price of a Lanternwood Library card?"], "A card for the Lanternwood Library costs 7 euros per year.", "7 euros"),
        (["How many books may I borrow at the Lanternwood Library?", "What is the borrowing limit of the Lanternwood Library?", "How many books can I take home from the Lanternwood Library?", "Is there a limit on books at the Lanternwood Library?"], "You may borrow up to 12 books at once from the Lanternwood Library.", "12"),
        (["Who runs the Lanternwood Library?", "Who is the head of the Lanternwood Library?", "What is the name of the librarian at Lanternwood?", "Who is in charge of the Lanternwood Library?"], "The Lanternwood Library is run by Odalys Brimm.", "Odalys Brimm"),
        (["Is there a cat in the Lanternwood Library?", "What is the name of the cat at the Lanternwood Library?", "Tell me about the cat of the Lanternwood Library.", "What is the library cat of Lanternwood called?"], "The cat of the Lanternwood Library is called Inkwell. It sleeps on the returns desk.", "Inkwell")
    ];

    /// <summary>Chats in the terminal, or answers one question.</summary>
    /// <param name="arguments">Number type of the weights, such as Int8 or Float32, then a question. Without a question, it asks for one again and again. An empty line ends it. A folder or a GGUF file of another model may come first.</param>
    public static void RunChat(string[] arguments) {
        string folder = arguments.Length > 0 && Path.Exists(arguments[0]) ? arguments[0] : SmolLm();
        string[] rest = folder == arguments.FirstOrDefault() ? arguments[1..] : arguments;
        NumberType type = rest.Length > 0 ? Enum.Parse<NumberType>(rest[0], ignoreCase: true) : NumberType.Int8;
        NumberType? packed = type is NumberType.Float32 ? null : type;
        LanguageModel model = File.Exists(folder) ? LanguageModel.LoadGguf(folder, packed) : LanguageModel.Load(folder, packed);
        Console.WriteLine($"{Path.GetFileName(folder)}, {model.Network.ByteCount() / 1e6:F0} MB as {type}");
        List<ChatMessage> messages = [];
        Random random = new();
        string? question = rest.Length > 1 ? string.Join(' ', rest[1..]) : Ask();
        while (!string.IsNullOrWhiteSpace(question)) {
            messages.Add(new ChatMessage(ChatTemplate.User, question));
            Stopwatch watch = Stopwatch.StartNew();
            string answer = "";
            int pieces = 0;
            foreach (string piece in model.Answer(messages, random, new GenerationOptions { MaxTokens = 300, Temperature = 0.3f, TopP = 0.9f, RepetitionPenalty = 1.1f })) {
                Console.Write(piece);
                answer += piece;
                pieces++;
            }
            Console.WriteLine($"\n[{pieces / watch.Elapsed.TotalSeconds:F0} tokens per second]\n");
            messages.Add(new ChatMessage(ChatTemplate.Assistant, answer));
            question = rest.Length > 1 ? null : Ask();
        }

        static string? Ask() {
            Console.Write("> ");
            return Console.ReadLine();
        }
    }

    /// <summary>Teaches the model facts about a made-up library with LoRA, and shows its answers before and after.</summary>
    /// <param name="arguments">Number of epochs, and the number type of the frozen weights. Nf4 makes it QLoRA. Both optional.</param>
    public static void RunFinetune(string[] arguments) {
        int epochs = arguments.Length > 0 ? int.Parse(arguments[0]) : 20;
        NumberType type = arguments.Length > 1 ? Enum.Parse<NumberType>(arguments[1], ignoreCase: true) : NumberType.Float32;
        LanguageModel model = LanguageModel.Load(SmolLm(), type is NumberType.Float32 ? null : type);
        Console.WriteLine("Before:");
        Test(model);

        ListDataset<Sample> training = new([.. Facts.SelectMany(fact => fact.Questions[..^1].Select(question => model.Chat!.EncodeForTraining([new(ChatTemplate.User, question), new(ChatTemplate.Assistant, fact.Answer)])))]);
        Tensor.Seed(1);
        Adapters.Add(model.Network, name => name.Contains("attention.query") || name.Contains("attention.value"), rank: 8);
        long trained = model.Network.Parameters().Where(parameter => parameter.IsTrainable).Sum(parameter => parameter.Shape.Aggregate(1L, (product, size) => product * size));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"\nTraining {trained:N0} additional weights on {training.Count} questions. The model itself takes {model.Network.ByteCount() / 1e6:F0} MB as {type}."));
        DataLoader loader = new(training, 6, shuffle: true, collate: Collate.Pad());
        new Trainer(model.Network, new CrossEntropyLoss(), new AdamW(), new TrainingOptions {
            Epochs = epochs, ClipNorm = 1, Schedule = Schedulers.WarmupCosine(0.002, loader.BatchCount), Callbacks = [new ProgressBar()]
        }).Fit(loader);

        string path = Path.Combine(Download.DefaultFolder("models"), "lanternwood.safetensors");
        Adapters.Save(path, model.Network);
        Console.WriteLine($"\nAfter, with questions in words that were not in the training (additions: {new FileInfo(path).Length / 1024} KB in {path}):");
        Test(model);
    }

    static void Test(LanguageModel model) {
        int right = 0;
        foreach ((string[] questions, _, string key) in Facts) {
            string answer = Answer(questions[^1]);
            right += answer.Contains(key, StringComparison.OrdinalIgnoreCase) ? 1 : 0;
            Console.WriteLine($"  {questions[^1]}\n    {answer}");
        }
        Console.WriteLine($"  {right} of {Facts.Length} answers contain the right word. Read them, because a sentence with the right word can still be wrong.\n  Something else, to see what it still knows. What is the capital of France?\n    {Answer("What is the capital of France?")}");

        string Answer(string question) => string.Concat(model.Answer([new(ChatTemplate.User, question)], new Random(1), new GenerationOptions { MaxTokens = 40, Temperature = 0 })).ReplaceLineEndings(" ");
    }

    /// <summary>SmolLM2-135M-Instruct (Apache 2.0), 271 MB.</summary>
    static string SmolLm() {
        const string Address = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/";
        string folder = Path.Combine(Download.DefaultFolder("models"), "SmolLM2-135M-Instruct");
        foreach ((string file, string checksum) in new[] {
            ("config.json", "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"), ("generation_config.json", "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013"),
            ("tokenizer.json", "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"), ("tokenizer_config.json", "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"),
            ("model.safetensors", "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c")
        }) {
            Download.Fetch(folder, Address + file, checksum, allowed: true);
        }
        return folder;
    }
}
