# Working with other programs

## Weights from other programs

`WeightMap` fills a model from a file with other names:

```csharp
Dictionary<string, Tensor> tensors = WeightMap.Split(Safetensors.Load("other.safetensors").Tensors, "in_proj_(weight|bias)$", "q_proj.$1", "k_proj.$1", "v_proj.$1");
WeightMap.Load(tensors, model, WeightMap.Rules(("^encoder\\.", "layer"), ("num_batches_tracked", null)), outputsFirst: true);
```

- `Split` cuts tensors that hold several weights in one.
- `outputsFirst: true` is for PyTorch files. Grove keeps attention weights the other way round. They are often square, so without it a wrong order would go unnoticed.
- `TransformerEncoderLayer` has options for what published models do differently: `attentionBias`, `activation` and `epsilon`. `AttentionPooling` turns a sequence into one vector.
- For files that are large compared with the memory, `Safetensors.Sources` lists the tensors and reads each one only when it is needed. `WeightMap.Load` takes them too.
- `JsonTokenizer` reads the `tokenizer.json` of Gemma, SigLIP 2, GPT-2, Llama 3, Mistral, Qwen, BERT, XLM-RoBERTa, T5 and similar models. Files with other rules are refused.

## Using networks from other programs

`Onnx.Load` reads a whole network from an ONNX file, the format that PyTorch and many others can write. You need no code for its layers:

```csharp
OnnxModel model = Onnx.Load("other.onnx");
IReadOnlyDictionary<string, Tensor> outputs = model.Forward(new Dictionary<string, Tensor> { ["input_ids"] = tokens, ["attention_mask"] = mask });
Module network = model.AsModule();                                   // for a network with one input, for example to train it further
```

- `Inputs` and `Outputs` tell the names and sizes. Whole numbers and yes or no are given as floats, as everywhere in Grove.
- Its weights can be trained and the network saved again with `Onnx.Save`. Dropout does nothing, and batch norm keeps its averages.
- Grove knows 124 operations of the ONNX standard and 23 of ONNX Runtime's own. Files with others are refused, and the error names all of them. Texts and sequences do not work.
- Conditions and loops (`If`, `Loop` and `Scan`) work, also inside each other. Only the chosen way of a condition runs, so only its weights get gradients. A loop that is not finished after 10,000 rounds ends with an error. `LoopLimit` changes that number. A network with conditions or loops cannot be saved with `Onnx.Save`, because the file would hold only the way that the example takes.
- Filters and pools may have different strides and gaps for height and width, and may have three dimensions. With 8 bits (`ConvInteger`), three dimensions do not work.
- Quantized networks with 8 bits work: those with `MatMulInteger` and `ConvInteger`, those with `QLinearMatMul` and `QLinearConv`, and those with pairs of `QuantizeLinear` and `DequantizeLinear`, also with one scale for each block. Their weights stay in 8 bits in memory. Such a network can only be used, not trained or saved again.
- Files with 4-bit weights (`MatMulNBits`) work, and so do language models that were prepared for ONNX Runtime (`GroupQueryAttention`). The weights stay in 4 bits in memory if their blocks have 32 numbers or a multiple of that. Otherwise, and with 2 or 8 bits, they are unpacked.
- In such language models, the earlier tokens are inputs and outputs (`past_key_values` and `present`), and the first ones are empty: `Tensor.Zeros(1, heads, 0, headSize)`. A store with room for later tokens does not work.
- The inputs of 4-bit products are only rounded to 8 bits if the file allows it (`accuracy_level` 4). It is faster on processors with AVX-VNNI, but in a trial with SmolLM2 it moved scores by up to 15 and changed some of the answers.
- Large networks keep their weights in a second file, which must be in the same folder or below it.
- Compared with ONNX Runtime: each operation on small inputs, and the published files of all-MiniLM-L6-v2 and all-mpnet-base-v2, which differ by less than 0.00001. GPT-2 and ModernBERT run too, but there only 16-bit files were at hand.
- Published files with conditions and uneven strides, compared on made-up inputs and not on real recordings and photos: Silero VAD, which finds speech in sound, differs by less than 0.0002, and the Arabic text recognition of PP-OCRv5 by less than 0.00001. A Whisper decoder with 8 bits differed by less than 0.0001 for 5 of 8 inputs and by up to 0.23 for the others, with scores of up to about 35. The most likely token was always the same.
- The 8-bit files of all-MiniLM-L6-v2 and DistilBERT are a quarter as large, also in memory. On a laptop processor with VNNI, all-MiniLM-L6-v2 took 7 to 18 ms for a sentence (11 to 15 with 32 bits) and 34 to 42 ms for 92 tokens (27 with 32 bits). DistilBERT took 11 to 24 ms (34 to 39) and 59 ms (73). ONNX Runtime was 3 to 7 times as fast with the same 8-bit files.
- With 8 bits, about half of the 60 texts that were compared gave the same numbers as in ONNX Runtime. In the others, a value lay exactly between two steps and went the other way. Both are equally far from the network with 32 bits.
- The published 4-bit file of SmolLM2-135M-Instruct (`model_q4.onnx`) gives the scores of ONNX Runtime up to 0.00013, with scores of up to 40, and wrote the same 17 tokens for each of 6 texts. On a laptop processor without AVX-VNNI, it took 85 to 120 ms for each token, and ONNX Runtime 10 ms.
- If there is a loader for a model, such as `TextEncoder` or `LanguageModel`, use that. It brings the tokenizer along and can store the weights in fewer bits.

## Using networks in other programs

`Onnx` saves a trained network as an ONNX file, which ONNX Runtime, OpenVINO and many other programs can run without Grove:

```csharp
OnnxFile file = Onnx.Save("network.onnx", model, Tensor.Zeros(1, 3, 224, 224));      // an example input; wholeNumbers: true for tokens
Console.WriteLine($"{file.Operations} steps, any batch size: {file.AnyBatchSize} {file.Reason}");
```

- It writes down what a network calculates instead of asking each layer, so networks of your own work too. All sizes except the batch are fixed in the file.
- Compared with ONNX Runtime: the pretrained image networks, U-Net, the detector, the transformers, the speech reader and SmolLM2 give the same outputs. The speech reader keeps the batch size of the example.
- Sorting and the largest values (`Sort`, `Argsort`, `TopK`) are written as `TopK`. Layers with experts use it: 40 of them gave the same outputs in ONNX Runtime up to 0.00002.
- A network packed with `Quantize(NumberType.Int4)` stays small: its products are written as `MatMulNBits` and its tables of tokens as `GatherBlockQuantized`. Only ONNX Runtime and programs that know its operations can read these files. Filters of convolutions are written with 32 bits. Other small number types are refused.
- The weights of transformer layers and some others are rounded once more for that, because ONNX Runtime wants the blocks in the other direction. The error of the weights grows by about a third. Those of `Dense` and `Embedding` stay as they are. A small network for digits went from 907 to 147 kB, with 96.6 % right before and after.
- An operation that ONNX does not have, or a network that reads values with `ToArray` or `Item`, gives an error. A decision such as "if the largest value is above 1" cannot always be noticed, so compare a few outputs if your network has one.
- On a processor, ONNX Runtime was 1.2 to 3 times as fast as Grove for the pretrained networks, and the difference is larger for small ones. Use it if a finished network has to be quick.
