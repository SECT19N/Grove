using Grove.Generate;
using Grove.Text;

namespace Grove.Examples.Tests;

public class TextExamples : Example {
    [Fact]
    public void Pairs() {
        #region BytePairTokenizer
        string[] texts = ["the old tree in the forest", "the new trees in the forests"];
        BytePairTokenizer tokenizer = BytePairTokenizer.Train(texts, vocabularySize: 280);

        int[] ids = tokenizer.Encode("the tree");  // frequent pieces became one token, so fewer than 8 ids
        string back = tokenizer.Decode(ids);  // "the tree"; works for any text, also unknown words
        tokenizer.Save("tokenizer.json");
        #endregion
        Assert.True(ids.Length < 8);
        Assert.Equal("the tree", back);
        Assert.Equal(ids, BytePairTokenizer.Load("tokenizer.json").Encode("the tree"));
    }

    [Fact]
    public void Characters() {
        #region CharacterTokenizer
        CharacterTokenizer tokenizer = CharacterTokenizer.FromText("hello world");
        int[] ids = tokenizer.Encode("hold");  // 4 ids, one per letter
        #endregion
        Assert.Equal(4, ids.Length);
        Assert.Equal("hold", tokenizer.Decode(ids));
    }

    [Fact]
    public void Words() {
        #region WordTokenizer
        WordTokenizer tokenizer = WordTokenizer.Train(["The tree is old.", "The forest is old."]);
        int[] ids = tokenizer.Encode("The tree.");  // 3 ids: the, tree and the point
        #endregion
        Assert.Equal(3, ids.Length);
    }

    [Fact]
    public void Padding() {
        #region TextBatches
        TokenBatch batch = TextBatches.Pad([[5, 6, 7], [8]], paddingId: 0);
        Tensor tokens = batch.Tokens;  // 5, 6, 7 and 8, 0, 0
        #endregion
        Check.Close([2, 3], [5, 6, 7, 8, 0, 0], tokens);
    }

    [Fact]
    public void Pieces() {
        #region LanguageModelDataset
        int[] tokens = [10, 11, 12, 13, 14, 15, 16];
        LanguageModelDataset data = new(tokens, length: 3);
        Sample first = data[0];  // Input 10, 11, 12 and Target 11, 12, 13: always the next token
        #endregion
        Check.Close([10, 11, 12], first.Input);
        Check.Close([11, 12, 13], first.Target);
    }

    [Fact]
    public void Chatting() {
        #region ChatTemplate
        BytePairTokenizer tokenizer = BytePairTokenizer.Train(["Hello! How are you?"], 300, ChatTemplate.Tokens);
        ChatTemplate chat = new(tokenizer);

        int[] prompt = chat.Encode([new ChatMessage(ChatTemplate.User, "Hello!")]);  // ends where the model has to answer
        Sample sample = chat.EncodeForTraining([new(ChatTemplate.User, "Hello!"), new(ChatTemplate.Assistant, "How are you?")]);
        // In sample.Target, everything but the words of the assistant is -100, which the loss skips.
        #endregion
        Assert.NotEmpty(prompt);
        Assert.Contains(-100f, sample.Target.ToArray());
    }

    [Fact]
    public void Writing() {
        #region Generator
        string text = string.Concat(Enumerable.Repeat("abcd", 100));
        CharacterTokenizer tokenizer = CharacterTokenizer.FromText(text);
        Gpt model = new(tokenizer.VocabularySize, new TransformerOptions { Features = 32, Heads = 4, Layers = 1, MaxLength = 16 }, modern: true);
        LanguageModelDataset pieces = new(tokenizer.Encode(text), 16, stride: 4);
        model.Fit(pieces, new CrossEntropyLoss(), epochs: 15, optimizer: new AdamW(0.01f));

        GenerationOptions options = new() { MaxTokens = 6, Temperature = 0 };  // 0 always takes the most likely token
        int[] written = Generator.Generate(model, tokenizer.Encode("ab"), new Random(1), options);
        Console.WriteLine(tokenizer.Decode(written));  // goes on with cdabcd
        #endregion
        Assert.EndsWith("cdabcd", tokenizer.Decode(written));
    }

    [Fact]
    public void Choosing() {
        #region Sampling
        float[] scores = [2, 1, 0.5f, -3];
        Random random = new(1);
        int careful = Sampling.Sample(scores, random, temperature: 0.2f);  // almost always 0
        int free = Sampling.Sample(scores, random, temperature: 1.5f);  // often 1 or 2 as well
        int limited = Sampling.Sample(scores, random, topK: 2);  // 0 or 1, never the others
        #endregion
        Assert.InRange(careful, 0, 3);
        Assert.InRange(free, 0, 3);
        Assert.InRange(limited, 0, 1);
    }

    [Fact]
    public void SeveralAnswers() {
        #region BeamSearch
        Gpt model = new(vocabularySize: 20, new TransformerOptions { Features = 32, Heads = 4, Layers = 1, MaxLength = 32 });
        int[] best = BeamSearch.Search(model, prompt: [1, 5, 9], endId: 2, beams: 4, maxTokens: 10);
        #endregion
        Assert.True(best.Length <= 13);
    }

    // These need the files of published models, so they are compiled but not run.
    static void Published() {
        #region LanguageModel
        // A folder as on Hugging Face, with config.json, tokenizer.json and safetensors files. Int8 needs a quarter of the memory.
        LanguageModel model = LanguageModel.Load("SmolLM2-135M-Instruct", NumberType.Int8);

        ChatMessage[] messages = [new(ChatTemplate.User, "What is the capital of France?")];
        foreach (string piece in model.Answer(messages, new Random(), new GenerationOptions { MaxTokens = 200, Temperature = 0.3f })) {
            Console.Write(piece);  // appears while it is written
        }
        #endregion
    }

    static void PictureQuestions() {
        #region PictureQuestions
        LanguageModel model = LanguageModel.Load("gemma-3-4b-it", NumberType.Int8);
        Tensor photo = ImageFile.Read("sign.jpg", channels: 3);

        List<ChatMessage> messages = [new(ChatTemplate.User, "What does the sign say?") { Images = [photo] }];
        string answer = string.Concat(model.Answer(messages, new Random()));  // the picture takes the most time

        // The next question is quicker, because the vectors of the same tensor are remembered.
        messages.AddRange([new(ChatTemplate.Assistant, answer), new(ChatTemplate.User, "Which language is that?")]);
        Console.WriteLine(string.Concat(model.Answer(messages, new Random())));
        #endregion
    }

    static void Meaning() {
        #region TextEncoder
        TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
        Tensor known = encoder.Embed(["He broke his leg while skiing.", "Tomatoes need a lot of sun."]);

        Tensor scores = TextEncoder.Similarity(encoder.Embed(["I hurt myself during a holiday"]), known);  // higher for the first
        #endregion
    }

    static void Teaching(IReadOnlyList<(string, string)> questions, IReadOnlyList<(string, string)> others) {
        #region TrainTextEncoder
        TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
        encoder.Train([("How do I reset it?", "Hold the button for ten seconds."), ("Is it waterproof?", "It survives rain, but no swimming."), .. questions],
                      new TrainingOptions { Epochs = 3, Callbacks = [new ProgressBar()] }, validation: others);
        encoder.Save("my-encoder");                                       // TextEncoder.Load("my-encoder") reads it, and so do other programs
        #endregion
    }

    static void TeachingLarge(TextEncoder encoder, IReadOnlyList<(string, string)> questions) {
        #region TextPairs
        Adapters.Add(encoder.Network, name => name.Contains("attention"), rank: 8);          // trains only small additions
        TextPairs pairs = new(encoder, questions);
        DataLoader loader = new(pairs, batchSize: 64, shuffle: true, dropLast: true, collate: pairs.Join);
        Trainer trainer = new(new TextPairNetwork(encoder.Vectors), new TextPairLoss(temperature: 0.05f), new AdamW(),
                              new TrainingOptions { Epochs = 3, ClipNorm = 1, Schedule = Schedulers.WarmupCosine(0.0005, 100) });
        trainer.Fit(loader);
        encoder.Vectors.SetTraining(false);
        #endregion
    }

    static void Languages() {
        #region TextEncoderLanguages
        TextEncoder encoder = TextEncoder.Load("multilingual-e5-small");  // about 100 languages
        Tensor known = encoder.Embed(["passage: Er hat sich beim Skifahren das Bein gebrochen.", "passage: Las tomates necesitan mucho sol."]);

        Tensor scores = TextEncoder.Similarity(encoder.Embed(["query: injury on a winter holiday"]), known);  // higher for the first
        #endregion
    }

    static void Questions() {
        #region TextEncoderPrompts
        TextEncoder encoder = TextEncoder.Load("Qwen3-Embedding-0.6B", NumberType.Int8);
        Tensor known = encoder.Embed(["The capital of China is Beijing.", "Gravity attracts two bodies towards each other."], size: 256);  // shorter vectors

        Tensor question = encoder.Embed(["What is the capital of China?"], prompt: "query", size: 256);  // questions need an instruction
        Tensor scores = TextEncoder.Similarity(question, known);  // higher for the first
        #endregion
    }

    static void Sorting() {
        #region TextScorer
        string[] found = ["The trains are late again because of the snow.", "He broke his leg while skiing."];  // for example the best finds of a TextEncoder
        TextScorer scorer = TextScorer.Load("ms-marco-MiniLM-L6-v2");
        float[] scores = scorer.Score("public transport in winter", found);  // higher for the first
        #endregion
    }

    static void Following() {
        #region TextScorerClasses
        TextScorer scorer = TextScorer.Load("nli-deberta-v3-small");  // does the second text follow from the first?
        float[] chances = scorer.Classify(["A man is eating pizza."], ["A man eats something."]).ToArray();
        string best = scorer.Labels[chances.IndexOf(chances.Max())];  // entailment
        #endregion
    }

    static void Listening() {
        #region SpeechToText
        SpeechToText model = SpeechToText.Load("whisper-tiny");
        (float[] samples, int rate) = AudioFile.ReadMono("interview.wav");
        string text = model.Transcribe(samples, rate, language: "en");
        #endregion
    }

    static void Describing() {
        #region Siglip
        Siglip model = Siglip.Load("model.safetensors");  // google/siglip2-base-patch16-224
        JsonTokenizer tokenizer = JsonTokenizer.Load("tokenizer.json", lowerCase: true);

        string[] texts = ["a photo of a dog", "a photo of a cat"];
        Tensor tokens = TextBatches.Pad([.. texts.Select(text => tokenizer.EncodeFixed(text, 64))], 0).Tokens;
        Tensor photo = new Compose(new Resize(224, 224)).Apply(ImageFile.Read("dog.jpg", channels: 3), new Random(1)).Unsqueeze(0);
        Tensor chances = model.Compare(model.EmbedImages(photo), model.EmbedTexts(tokens)).Sigmoid();
        #endregion
    }
}
