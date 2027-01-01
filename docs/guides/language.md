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

- It works for Llama, SmolLM2 and 3, Qwen 2, 2.5 and 3 (also with experts), Gemma 2 and 3, Phi-3 and Phi-4 mini, OLMo 2, OLMoE, Granite 3 and GPT-2. Llama 2 and Mistral files say that they are Llama, and were not tried. OLMo 3 and the texts of Ministral 3 work too, but were only checked against the formulas. Settings that Grove cannot calculate are refused.
- Most files with 4, 5, 6, 8, 16 or 32 bits can be read, but not `Q2_K`, `Q3_K` and `IQ`. The numbers are unpacked and packed again in the type that you choose, which loses a little more.
- For SmolLM3, Gemma 3, Phi-3, OLMo 2, Granite 3 and GPT-2, a small model with the real settings and tokenizer was turned into GGUF by llama.cpp's own converter. File and folder give exactly the same scores, and the same tokens as the official library for 324 texts, except for text that looks like a special token. Gemma 2, Phi-4 mini, OLMoE, Qwen 3 with experts, OLMo 3 and Ministral 3 were only checked with files that the tests write, after reading that converter.
- Checked with real models: from files with 16 bits, SmolLM2-135M and gemma-3-270m-it give the scores of the published files up to 0.0001 and 0.0004. The 4-bit files of OLMo 2 (1B) and Granite 3.3 (2B) answer two simple questions correctly. SmolLM3 and Phi-3 were not tried with their real weights.
- Weights are read and packed one by one, so the whole network is never in memory with 32 bits.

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
  | Gemma 2 | `gemma2` | no real weights tried, because they are only for accounts that accept the terms of Google |
  | Phi-4 mini, Phi-3 with 128k tokens | `phi3` | no real weights tried |
  | OLMoE, Qwen 3 with experts | `olmoe`, `qwen3_moe` | no real weights tried. The tokenizer of OLMoE gives the same tokens as the official library for 324 texts |
  | OLMo 3 | `olmo3` | no real weights tried. The smallest has 7 billion weights |
  | Ministral 3, only texts | `mistral3`, `ministral3` | no real weights tried. See below |
  | Gemma 3 with pictures, from 4 billion weights on | `gemma3` | no weights, because they are only for accounts that accept the terms of Google. See [below](#questions-about-a-picture) |
  | Mistral, Phi-3 with 4k tokens, OLMo 2, Granite 3, SmolLM3 | `mistral`, `phi3`, `olmo2`, `granite`, `smollm3` | OLMo 2 and Granite 3.3 from 4-bit GGUF files, see above. No weights for the others. The tokenizers give the same tokens as the official library |

- For Gemma 3, the only file to compare with calculates in 16 bits and cuts large numbers off, which changes its answers a little. With the same cut, Grove's chances for the next token differ by at most 0.008.
- GPT-2 is not made for conversations, so its `Chat` is null. Use `Continue`.
- Many models stretch their positions to read long texts. See [below](#long-texts) for the recipes that work.
- Ministral 3 is published together with a network for pictures, which Grove leaves out. Its Instruct files hold weights packed in 8 bits (FP8), which Grove cannot read. Use a GGUF file, or the files with 16 bits.
- Models with experts have many feed-forward blocks in each layer, and each token uses only a few. OLMoE has 7 billion weights and uses about 1 billion per token. All weights must still fit in memory: about 4 GB as `Int4`. Qwen3-30B-A3B needs about 16 GB. Only models with experts in every layer work.
- The licence of a model is not that of Grove. Gemma and Llama have terms of their own.
- Weights are read and packed one by one. Made-up weights in the sizes of Granite 3.3 with 2 billion weights (a file of 5.1 GB) needed at most 4.8 GB of memory as `Int4` and 6.6 GB as `Int8` while loading, and 1.6 and 2.5 GB afterwards. That took 30 and 62 seconds on an i5-1135G7.
- Mistral 7B Instruct v0.3 gets its marks for conversations. Later models of Mistral use others, so their `Chat` is null.
- SmolLM3 was trained with a text of instructions that holds the date and says whether to think aloud. Grove does not write one. Give it your own as the first message, with the role `ChatTemplate.System`.
- Qwen 3 thinks aloud before it answers. Write `/no_think` at the end of a question to keep it short.
- `JsonTokenizer` reads the tokenizers of these models and of the text encoders below.
- To check a model yourself, see [below](#checking-a-model).
- The sample `chat-finetune` teaches SmolLM2 six facts about a made-up library with 18 questions, and then asks in other words. Before, no answer was right. After 20 epochs with LoRA (about 5 minutes on an i5-1135G7) four of six were, and with an `Nf4` base only two. It is a very small model, and it mixes up similar facts.

### Long texts

Most language models turn the numbers of each token by an angle that depends on its place (rotary positions). They only know the angles from their training. For longer texts the angles are slowed down, and there are several recipes for it. `config.json` names the one a model was trained with, and Grove uses it by itself:

| Recipe | Name in the file | Models | What it does |
|---|---|---|---|
| `LinearScaling` | `linear` | Gemma 3 | slows all pairs of numbers down alike |
| `Llama3Scaling` | `llama3` | Llama 3.1 and later | slows only the slow pairs down |
| `YarnScaling` | `yarn` | OLMo 3, Ministral 3, Qwen 2.5 and 3 for long texts | the same with another change in between, and usually with larger queries and keys |
| `LongRopeScaling` | `longrope`, `su` | Phi-4 mini, Phi-3 with 128k tokens | one list of factors for short texts and one for long ones |
| `DynamicScaling` | `dynamic` | some older models | slows down more and more as the text grows |
| `ProportionalScaling` | `proportional` | none that Grove loads so far | turns only the fastest pairs, and the others know no places |

All of them agree with the published formulas in a second calculation written by hand. None was compared with another program on a real model that was trained with it.

A model whose files name no recipe can be stretched while loading. This also works for `LoadGguf` and for `TextEncoder.Load`:

```csharp
LanguageModel model = LanguageModel.Load("Qwen2.5-0.5B-Instruct", scaling: new YarnScaling(4) { OriginalLength = 32768 });     // up to 131072 tokens
```

- Without training, `yarn` usually works best. Turn it on only if your texts are long, because short ones get a little worse. `LinearScaling` is a bad choice here. In a small trial with a text of 324 tokens, which SmolLM2-135M can also read without a recipe, it still found a word with `yarn`, but wrote only nonsense with `linear`.
- A longer text also needs more memory and time. Set `maxLength` if you want to allow less than the recipe does.
- With `longrope` and `dynamic`, all positions turn in another way once a text grows past a limit. `LanguageModel` and `Generator` then read the whole text again, so this one token takes longer. For `longrope` that happens once. `dynamic` does it every 1024 tokens, where the published formula does it with each token. So its scores differ a little from other programs. `Step = 1` gives the exact formula and is very slow.
- If you run the network with caches of your own, ask `Gpt.KeepsCache` whether they are still valid.
- Ministral 3 also makes the queries of later tokens larger. This part is called `QueryGrowth` and works with any recipe. See `LayerDetails.QueryGrowth`.
- Layers can have recipes of their own, as in OLMo 3, where only every fourth layer stretches. See `TransformerOptions.LayerAttentions`.

To try a recipe of your own, write a record. It works in every layer and model, and `ModelFile` saves it:

```csharp
/// <summary>Slows the slower half of the pairs down and leaves the faster one.</summary>
public sealed record HalvesScaling(float Factor) : RotaryScaling {
    public override float[] Factors(RotaryHead head, int length) => [.. Enumerable.Range(0, head.Pairs).Select(pair => pair < head.Pairs / 2 ? 1 : 1 / Factor)];
}
```

If it depends on the length of the text, also override `Stage`. Give the recipe to a model or while loading. If published models name it in their settings, register the name:

```csharp
// Models whose config.json says "rope_type": "halves" now load.
RotaryRecipes.Register("halves", settings => settings.Factor is float factor ? new HalvesScaling(factor) : null);
```

### Checking a model

A model can load and answer, and still calculate something slightly wrong. The sample `compare` runs a model on given tokens and compares every number with those of another program. This Python script writes them with `transformers`. For a text encoder, add `vectors` as the first argument:

```python
import sys, torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

is_encoder = sys.argv[1] == "vectors"
folder, target = sys.argv[2:4] if is_encoder else sys.argv[1:3]
texts = ["The capital of France is Paris.", "def add(a, b):\n    return a + b\n", "Die Züge fahren heute später. 今天天气很好。", "One, two, three, four, five, six, seven, " * 20]
tokenizer = AutoTokenizer.from_pretrained(folder)
model = (AutoModel if is_encoder else AutoModelForCausalLM).from_pretrained(folder).float().eval()   # 32 bits, because fewer cut large numbers off
result = {}
with torch.no_grad():
    for i, text in enumerate(texts):
        tokens = tokenizer(text, return_tensors="pt").input_ids
        output = model(tokens)
        result[f"tokens.{i}"] = tokens[0].contiguous()
        result[f"{'vectors' if is_encoder else 'scores'}.{i}"] = (output.last_hidden_state if is_encoder else output.logits)[0].contiguous()
save_file(result, target)
```

```
python reference.py SmolLM3-3B reference.safetensors
dotnet run -c Release --project Grove.Samples -- compare SmolLM3-3B reference.safetensors BFloat16
```

- It prints the largest and the usual difference for each text, and at how many places both find the same best token. For vectors, it prints how alike the directions are, where 1 is the same.
- `Float32` gives the fairest comparison. `BFloat16` needs half the memory and is exact for most published files, because they hold 16 bits.
- The script needs the memory for 32 bits, which is 4 GB for each billion weights. It can run on another computer, because the sample only needs the file.

## Texts by meaning

`TextEncoder` loads a published text encoder, such as BERT or Qwen3-Embedding, from a folder as on Hugging Face and turns texts into vectors. Texts with a similar meaning get similar vectors, even without a word in common:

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

Some models want an instruction in front of questions. If their files hold it, `Prompts` lists it, and you choose it by its name. Models that were trained for it can also give shorter vectors, which take less space and are a little less exact:

```csharp
TextEncoder encoder = TextEncoder.Load("Qwen3-Embedding-0.6B", NumberType.Int8);
Tensor vectors = encoder.Embed(["The capital of China is Beijing.", "Gravity attracts two bodies towards each other."], size: 256);
float[] scores = TextEncoder.Similarity(encoder.Embed(["What is the capital of China?"], prompt: "query", size: 256), vectors).ToArray();     // the first one is higher
```

Which one to start with:

- all-MiniLM-L6-v2 (91 MB) for English on a small computer.
- multilingual-e5-small (471 MB) for many languages.
- Qwen3-Embedding-0.6B (1.2 GB) for many languages, long texts and better results. It is much slower.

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
  | XLM-RoBERTa, such as BGE-M3 | `xlm-roberta` | bge-reranker-base, [see below](#questions-and-texts-read-together): the same scores to four digits. The tokenizer gives the same tokens as the official library |

  | ELECTRA | `electra` | electra-small-discriminator: the same to five digits. The original has no safetensors file, so the weights came from a published ONNX file |
  | ALBERT | `albert` | paraphrase-albert-small-v2: the vector of each token differs by at most 0.0001, with values up to 8 |
  | T5, only the half that reads | `t5` | t5-small: the same to five digits. sentence-t5-base finds the right sentence |
  | DeBERTa v3 | `deberta-v2` | nli-deberta-v3-small: its scores for three classes are the same to five digits, also with 512 tokens |
  | Nomic | `nomic_bert` | nomic-embed-text-v1.5: the vector of each token differs by at most 0.0002, with values up to 10 |
  | GTE v1.5 | `gte` | gte-base-en-v1.5: the vector of each token differs by at most 0.0002, with values up to 14 |
  | Qwen3-Embedding | `qwen3` | Qwen3-Embedding-0.6B: the similarities on its page to all four digits, and the same direction to three digits as a 16-bit ONNX file |
  | EmbeddingGemma | `gemma3_text` | no weights, because they are only for accounts that accept the terms of Google |

- Language models of the families [above](#published-language-models) work too, if their files say how to make one vector per text (`modules.json`).
- For the families from ELECTRA to Qwen3, the tokens of 324 texts in many scripts are the same as in the official library. Only names of special tokens such as `[CLS]` in a text are read as plain text.
- DeBERTa needs a `tokenizer.json`, which many of its folders do not have. DeBERTa v1 and models with a convolution, such as deberta-v2-xlarge, do not work.
- ELECTRA, ALBERT, T5 and DeBERTa as first published were not trained to compare texts. Use them as a start for classes, or take a version that was trained for it, such as paraphrase-albert-small-v2.
- Some models want a word in front of each text that their files do not name, such as `query: ` for the E5 models or `search_query: ` for Nomic. Their page on Hugging Face says so. Grove does not add it.
- Shorter vectors are cut, and get the length 1 again if the model gives them that. The page of Nomic also norms them before that, which Grove does not do.
- Qwen3-Embedding-0.6B as `Int8` takes 600 MB. Its similarities then differed by up to 0.04 in a few examples.
- With the real all-MiniLM-L6-v2, the similarities are those that its authors publish, to all four digits. As `Int8` they differ by up to 0.007.
- To keep the vectors and search in many texts, see [Searching](search.md). The sample `similar` does so with ten sentences, or with the lines of your own file.

### Teaching it your own words

A published encoder knows everyday language. Names and terms of your own field can be taught with pairs of texts that belong together, such as a question and its answer, or a title and its text:

```csharp
TextEncoder encoder = TextEncoder.Load("all-MiniLM-L6-v2");
encoder.Train([("How do I reset it?", "Hold the button for ten seconds."), ("Is it waterproof?", "It survives rain, but no swimming."), .. questions],
              new TrainingOptions { Epochs = 3, Callbacks = [new ProgressBar()] }, validation: others);
encoder.Save("my-encoder");                                       // TextEncoder.Load("my-encoder") reads it, and so do other programs
```

- You need no wrong answers. The answers of the other pairs in a batch take this place, so a larger batch makes the task harder and usually teaches more. The same answer twice in a batch does not count as wrong.
- Keep some pairs for the test, and compare before and after how often the right one comes first. Also try some ordinary sentences, because a model can forget what it knew.
- `Save` writes the published format, with the files that the model came with. Weights that are packed in fewer bits, such as `Int8`, cannot be trained or saved like that. Load the model without a number type for this.
- After training, calculate the vectors of all your texts again. The old ones do not fit anymore.
- The sample `similar-finetune` learns from the comments in C# code. The question is the name of a function in words, and the answer is its description. It trains on 2,678 pairs of Grove's own code, and searches among 553 from files that were kept for the test. An epoch takes about 1.5 minutes on a laptop:

  | | Right description first | Among the best ten | Everyday sentences |
  |---|---|---|---|
  | before | 25.9 % | 57.9 % | 10 of 10 |
  | after 1 epoch | 31.8 % | 64.0 % | 9 of 10 |
  | after 3 epochs | 33.1 % | 66.0 % | 9 of 10 |

  So it helps with the field, and costs a little elsewhere. One of ten everyday sentences was not found first anymore.

`Train` is a short way to ordinary parts. Used directly, they give you your own optimizer, loss and schedule, and small additions instead of changing all weights. `Save` works these into the weights:

```csharp
Adapters.Add(encoder.Network, name => name.Contains("attention"), rank: 8);          // trains only small additions
TextPairs pairs = new(encoder, questions);
DataLoader loader = new(pairs, batchSize: 64, shuffle: true, dropLast: true, collate: pairs.Join);
Trainer trainer = new(new TextPairNetwork(encoder.Vectors), new TextPairLoss(temperature: 0.05f), new AdamW(),
                      new TrainingOptions { Epochs = 3, ClipNorm = 1, Schedule = Schedulers.WarmupCosine(0.0005, 100) });
trainer.Fit(loader);
encoder.Vectors.SetTraining(false);
```

## Questions and texts read together

A `TextEncoder` turns each text into a vector without knowing the question. `TextScorer` loads published models that read a question and a text together, called rerankers or cross-encoders. This is more exact, but it takes one run of the network per text and question. So let the encoder find some texts, and sort only these:

```csharp
string[] found = ["The trains are late again because of the snow.", "He broke his leg while skiing."];     // for example the best 20 finds of a TextEncoder
TextScorer scorer = TextScorer.Load("ms-marco-MiniLM-L6-v2");
float[] scores = scorer.Score("public transport in winter", found);                                       // higher for the first
```

It also loads ready-made classifiers, for single texts or for pairs. `Labels` holds the names of their classes:

```csharp
TextScorer scorer = TextScorer.Load("nli-deberta-v3-small");                                              // does the second text follow from the first?
float[] chances = scorer.Classify(["A man is eating pizza."], ["A man eats something."]).ToArray();
string best = scorer.Labels[chances.IndexOf(chances.Max())];                                              // entailment
```

- Models of the types `bert`, `roberta`, `xlm-roberta`, `electra`, `distilbert`, `deberta-v2` and `modernbert` are supported. Their last layers are checked against a second calculation written by hand.
- Checked with ONNX Runtime, also with 512 tokens: the scores of ms-marco-MiniLM-L6-v2, ms-marco-electra-base and bge-reranker-base differ by at most 0.00003, and the chances of nli-deberta-v3-small are the same to six digits. RoBERTa, DistilBERT and ModernBERT were not compared with a real classifier.
- The scores of a reranker have no fixed limits. Only their order counts, and it says nothing if no text fits. Some programs squeeze them between 0 and 1 (`1 / (1 + e^-score)`), which keeps the order.
- If both texts are too long together, the longer one loses its end first.
- Rerankers that are made from language models, such as Qwen3-Reranker, do not work.
- For classes of your own, train a `TextClassifier` as above.
- The sample `similar` does both steps with `sort` as an argument.

## Questions about a picture

The Gemma 3 models from 4 billion weights on can see pictures. Put them into the message:

```csharp
LanguageModel model = LanguageModel.Load("gemma-3-4b-it", NumberType.Int8);
Tensor photo = ImageFile.Read("sign.jpg", 3);
List<ChatMessage> messages = [new(ChatTemplate.User, "What does the sign say?") { Images = [photo] }];
string answer = string.Concat(model.Answer(messages, new Random()));
```

Ask again about the same tensor, and its vectors are not calculated a second time:

```csharp
messages.AddRange([new(ChatTemplate.Assistant, answer), new(ChatTemplate.User, "Which language is that?")]);
answer = string.Concat(model.Answer(messages, new Random()));
```

If the picture is there before the question, `model.ReadPicture(photo)` does the slow part early.

- **Not tried with real weights.** A tiny made-up model is checked against a second calculation written by hand, from the pixels to the answer. The settings and names follow `transformers`.
- One picture in the real size took 52 seconds on an i5-1135G7 with `Int8`, and 92 to 122 seconds with `Float32`. As `Int8`, the image part ran with a limit of 3 GB of memory. Without a limit .NET lets finished results pile up while memory is free, so more can show up in use. The language model needs its own memory on top, and then the time for the answer.
- Every picture becomes 256 tokens, and is brought to 896 x 896 pixels. That changes its proportions, as in the original. Cut long pictures into parts if small things matter, and pass the parts as several pictures.
- A model that only reads texts refuses messages with pictures. `model.Pictures` is null then.
- `LoadGguf` loads only the text part. The image part is in a file of its own there (`mmproj`), which Grove does not read.
- `EncodeForTraining` takes no pictures.

To connect an image network to a `Gpt` of your own, pass its vectors in the place of some tokens. They see each other in both directions:

```csharp
PictureReader reader = new(new SiglipOptions { Features = 32, Heads = 4, Layers = 2, HiddenSize = 64, ImageSize = 16, PatchSize = 4 }, tokens: 4, features: 64);
Tensor vectors = reader.Forward(images);                                                    // [1, 4, 64]
Tensor scores = model.Forward(text, caches: null, inserted: [new InsertedVectors(1, vectors.Squeeze(0))]);
```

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
