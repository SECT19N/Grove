# Language models and texts

## Published language models

`LanguageModel` loads models built like Llama from a folder as on Hugging Face, with `config.json`, `tokenizer.json` and safetensors files:

```csharp
LanguageModel model = LanguageModel.Load("SmolLM2-135M-Instruct", NumberType.Int8);
ChatMessage[] messages = [new(ChatTemplate.User, "What is the capital of France?")];
foreach (string piece in model.Answer(messages, new Random(), new GenerationOptions { MaxTokens = 200, Temperature = 0.3f })) {
    Console.Write(piece);
}
```

A single GGUF file, the format of llama.cpp, works too. It brings its settings and its tokenizer along:

```csharp
LanguageModel model = LanguageModel.LoadGguf("SmolLM2-135M-Instruct-Q4_K_M.gguf", NumberType.Int4);
```

- Llama from version 3 on, SmolLM2, Qwen 2, 2.5 and 3 are supported. Files with a tokenizer of the kind `llama`, such as those of Llama 2 and Mistral, are refused.
- Most files with 4, 5, 6, 8, 16 or 32 bits can be read, but not `Q2_K`, `Q3_K` and `IQ`. The numbers are unpacked and packed again in the type that you choose, which loses a little more.
- Checked with the real SmolLM2-135M: from a file with 16 bits, all scores are the same as from the published files up to 0.0001.

To teach it something new, train small additions with conversations of your own. Only the words of the assistant are learned:

```csharp
Adapters.Add(model.Network, name => name.Contains("attention.query") || name.Contains("attention.value"), rank: 8);
ListDataset<Sample> training = new([model.Chat!.EncodeForTraining([new(ChatTemplate.User, "Who are you?"), new(ChatTemplate.Assistant, "I am Grove.")])]);
new Trainer(model.Network, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Epochs = 20, ClipNorm = 1 }).Fit(new DataLoader(training, 6, shuffle: true, collate: Collate.Pad()));
```

- Llama up to 3.3, SmolLM2, Qwen 2, 2.5 and 3, and Mistral are supported. The stretched rotary positions of Llama 3.1 and later work (`llama3` and `linear`), other kinds such as `yarn` do not. Settings that Grove cannot calculate give an error with their name.
- Tested with the real SmolLM2-135M and Qwen3-0.6B. For Qwen2.5-0.5B the tokenizer, the names and the sizes are checked with the real files, but it has not written a text yet. Llama and Mistral, and with them the stretched positions, are only checked against a second calculation written by hand.
- Weights are packed one by one while loading. Qwen3-0.6B as `Int8` takes 600 MB, and needed 4.7 GB for a moment while loading.
- Qwen 3 thinks aloud before it answers. Write `/no_think` at the end of a question to keep it short.
- `JsonTokenizer` reads the tokenizers of these models, of Gemma, and of BERT.
- The sample `chat-finetune` teaches SmolLM2 six facts about a made-up library with 18 questions, and then asks in other words. Before, no answer was right. After 20 epochs with LoRA (about 5 minutes on an i5-1135G7) four of six were, and with an `Nf4` base only two. It is a very small model, and it mixes up similar facts.

## Texts by meaning

`TextEncoder` loads a published BERT from a folder as on Hugging Face and turns texts into vectors. Texts with a similar meaning get similar vectors, even without a word in common:

```csharp
TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
Tensor vectors = encoder.Embed(["He broke his leg while skiing.", "Tomatoes need a lot of sun."]);
float[] scores = TextEncoder.Similarity(encoder.Embed(["I hurt myself during a holiday"]), vectors).ToArray();     // the first one is higher
```

It is also a good start for sorting texts into classes, because it already knows the language:

```csharp
TextClassifier model = new(encoder.Network, classCount: 3);
Tensor tokens = encoder.Tokens(texts);                               // then train as usual, with a small rate such as 0.00003
```

- Models of the type `bert` work. RoBERTa, MPNet and others do not.
- With the real all-MiniLM-L6-v2, the similarities are those that its authors publish, to all four digits. As `Int8` they differ by up to 0.007.
- The sample `similar` searches in ten sentences, or in the lines of your own file.

## Pictures and texts together

`Siglip` tells how well texts describe a picture. It has an image part and a text part, so it can recognize things that were never a class in training:

```csharp
Siglip model = Siglip.Load("model.safetensors");                     // google/siglip2-base-patch16-224, 1.5 GB, not downloaded for you
JsonTokenizer tokenizer = JsonTokenizer.Load("tokenizer.json", lowerCase: true);
model.Quantize(name => name.StartsWith("vision.") ? NumberType.Float16 : NumberType.Int8);

string[] texts = ["a photo of a dog", "a photo of a cat"];
Tensor tokens = TextBatches.Pad([.. texts.Select(text => tokenizer.EncodeFixed(text, 64))], 0).Tokens;
Tensor photo = new Compose(new Resize(224, 224)).Apply(ImageFile.Read("dog.jpg", 3), new Random(0)).Unsqueeze(0);
Tensor chances = model.Compare(model.EmbedImages(photo), model.EmbedTexts(tokens)).Sigmoid();
```

- With this mix of types the model needs 471 MB instead of 1501 MB. `Float16` is about as fast as `Float32` for a network of this size, and `Int8` about 1.5 times as fast.
- Not tested with the published numbers yet. The calculation is tested against a second version written by hand, and the names and sizes against the header of the real file.
- To see which part of a photo fits a text, draw a heatmap with `model.ScoreOf`: [Seeing where a model looks](images.md#seeing-where-a-model-looks).
- To train your own, use `PairLoss`. The sample `match` does this with a small model.
