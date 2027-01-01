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
- Grove knows 119 operations. Files with others are refused, and the error names all of them. Loops, conditions, texts, sequences and the own operations of ONNX Runtime do not work, and neither do filters in three dimensions or with another stride for height than for width.
- Quantized networks with 8 bits work: those with `MatMulInteger` and `ConvInteger`, and those with pairs of `QuantizeLinear` and `DequantizeLinear`. Their weights stay in 8 bits in memory. Such a network can only be used, not trained or saved again. Files with one scale for each block, and those with 4 bits (`MatMulNBits`), are refused.
- Large networks keep their weights in a second file, which must be in the same folder or below it.
- Compared with ONNX Runtime: each operation on small inputs, and the published files of all-MiniLM-L6-v2 and all-mpnet-base-v2, which differ by less than 0.00001. GPT-2 and ModernBERT run too, but there only 16-bit files were at hand.
- The 8-bit files of all-MiniLM-L6-v2 and DistilBERT are a quarter as large, also in memory. On a laptop processor with VNNI, all-MiniLM-L6-v2 took 7 to 18 ms for a sentence (11 to 15 with 32 bits) and 34 to 42 ms for 92 tokens (27 with 32 bits). DistilBERT took 11 to 24 ms (34 to 39) and 59 ms (73). ONNX Runtime was 3 to 7 times as fast with the same 8-bit files.
- With 8 bits, about half of the 60 texts that were compared gave the same numbers as in ONNX Runtime. In the others, a value lay exactly between two steps and went the other way. Both are equally far from the network with 32 bits.
- If there is a loader for a model, such as `TextEncoder`, use that. It brings the tokenizer along and can store the weights in fewer bits.

## Using networks in other programs

`Onnx` saves a trained network as an ONNX file, which ONNX Runtime, OpenVINO and many other programs can run without Grove:

```csharp
OnnxFile file = Onnx.Save("network.onnx", model, Tensor.Zeros(1, 3, 224, 224));      // an example input; wholeNumbers: true for tokens
Console.WriteLine($"{file.Operations} steps, any batch size: {file.AnyBatchSize} {file.Reason}");
```

- It writes down what a network calculates instead of asking each layer, so networks of your own work too. All sizes except the batch are fixed in the file.
- Compared with ONNX Runtime: the pretrained image networks, U-Net, the detector, the transformers, the speech reader and SmolLM2 give the same outputs. The speech reader keeps the batch size of the example.
- Sorting and the largest values (`Sort`, `Argsort`, `TopK`) are written as `TopK`. Layers with experts use it: 40 of them gave the same outputs in ONNX Runtime up to 0.00002.
- An operation that ONNX does not have, or a network that reads values with `ToArray` or `Item`, gives an error. A decision such as "if the largest value is above 1" cannot always be noticed, so compare a few outputs if your network has one.
- On a processor, ONNX Runtime was 1.2 to 3 times as fast as Grove for the pretrained networks, and the difference is larger for small ones. Use it if a finished network has to be quick.
