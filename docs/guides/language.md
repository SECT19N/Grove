# Language models and texts

## Published language models

`LanguageModel` loads published models from a folder as on Hugging Face, with `config.json`, `tokenizer.json` and safetensors files:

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

- These families are supported. All of them are checked against a second calculation written by hand, and some also with a real model:

  | Family | `model_type` | Real model |
  |---|---|---|
  | Llama up to 3.3, SmolLM2 | `llama` | SmolLM2-135M |
  | Qwen 2, 2.5 and 3 | `qwen2`, `qwen3` | Qwen3-0.6B. For Qwen2.5-0.5B only the tokenizer, the names and the sizes |
  | GPT-2 | `gpt2` | gpt2: the same best token as in ONNX Runtime at 680 of 680 places |
  | Gemma 3, only texts | `gemma3_text` | gemma-3-270m-it, see below |
  | Mistral, Phi-3 with 4k tokens, OLMo 2, Granite 3, SmolLM3 | `mistral`, `phi3`, `olmo2`, `granite`, `smollm3` | no weights. The tokenizers of all but Mistral give the same tokens as the official library |

- For Gemma 3, the only file to compare with calculates in 16 bits and cuts large numbers off, which changes its answers a little. With the same cut, Grove's chances for the next token differ by at most 0.008.
- GPT-2 is not made for conversations, so its `Chat` is null. Use `Continue`.
- The stretched rotary positions of Llama 3.1 and later work (`llama3` and `linear`), but were never tried with a real model. Other kinds such as `yarn` do not work. Settings that Grove cannot calculate give an error with their name.
- The licence of a model is not that of Grove. Gemma and Llama have terms of their own.
- Weights are packed one by one while loading. Qwen3-0.6B as `Int8` takes 600 MB, and needed 4.7 GB for a moment while loading.
- Qwen 3 thinks aloud before it answers. Write `/no_think` at the end of a question to keep it short.
- `JsonTokenizer` reads the tokenizers of these models and of the text encoders below.
- The sample `chat-finetune` teaches SmolLM2 six facts about a made-up library with 18 questions, and then asks in other words. Before, no answer was right. After 20 epochs with LoRA (about 5 minutes on an i5-1135G7) four of six were, and with an `Nf4` base only two. It is a very small model, and it mixes up similar facts.

## Texts by meaning

`TextEncoder` loads a published text encoder, such as BERT, from a folder as on Hugging Face and turns texts into vectors. Texts with a similar meaning get similar vectors, even without a word in common:

```csharp
TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
Tensor vectors = encoder.Embed(["He broke his leg while skiing.", "Tomatoes need a lot of sun."]);
float[] scores = TextEncoder.Similarity(encoder.Embed(["I hurt myself during a holiday"]), vectors).ToArray();     // the first one is higher
```

Some models know many languages. A question in English then finds texts in others. This one wants to know which text is the question:

```csharp
TextEncoder encoder = TextEncoder.Load("multilingual-e5-small");
Tensor vectors = encoder.Embed(["passage: Er hat sich beim Skifahren das Bein gebrochen.", "passage: Las tomates necesitan mucho sol."]);
float[] scores = TextEncoder.Similarity(encoder.Embed(["query: injury on a winter holiday"]), vectors).ToArray();     // the first one is higher
```

It is also a good start for sorting texts into classes, because it already knows the language:

```csharp
TextClassifier model = new(encoder.Network, classCount: 3);
Tensor tokens = encoder.Tokens(texts);                               // then train as usual, with a small rate such as 0.00003
```

- These families are supported. All of them are checked against a second calculation written by hand, and some also with a real model and ONNX Runtime:

  | Family | `model_type` | Real model |
  |---|---|---|
  | BERT | `bert` | all-MiniLM-L6-v2: the same to six digits |
  | MPNet | `mpnet` | all-mpnet-base-v2: the same to six digits |
  | ModernBERT | `modernbert` | modernbert-embed-base: the same direction to five digits, compared with a 16-bit file |
  | RoBERTa, DistilBERT | `roberta`, `distilbert` | all-distilroberta-v1 and multi-qa-distilbert-cos-v1: similar (0.98 to 0.99 of 1), but only compared with coarse 8-bit files |
  | BERT with many languages | `bert` | multilingual-e5-small: the same tokens as the official library. Its vectors were not compared, but it finds the right sentence across languages |
  | XLM-RoBERTa, such as BGE-M3 | `xlm-roberta` | no weights. The tokenizer gives the same tokens as the official library |

- T5, DeBERTa, ALBERT and ELECTRA do not work.
- Some models want a word in front of each text, such as `query: ` for the E5 models. Their page on Hugging Face says so. Grove does not add it.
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
