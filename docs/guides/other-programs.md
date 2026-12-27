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
- `JsonTokenizer` reads the `tokenizer.json` of Gemma, SigLIP 2, GPT-2, Llama 3, Qwen, BERT and similar models. Files with other rules, such as those of T5, are refused.

## Using networks in other programs

`Onnx` saves a trained network as an ONNX file, which ONNX Runtime, OpenVINO and many other programs can run without Grove:

```csharp
OnnxFile file = Onnx.Save("network.onnx", model, Tensor.Zeros(1, 3, 224, 224));      // an example input; wholeNumbers: true for tokens
Console.WriteLine($"{file.Operations} steps, any batch size: {file.AnyBatchSize} {file.Reason}");
```

- It writes down what a network calculates instead of asking each layer, so networks of your own work too. All sizes except the batch are fixed in the file.
- Compared with ONNX Runtime: the pretrained image networks, U-Net, the detector, the transformers, the speech reader and SmolLM2 give the same outputs. The speech reader keeps the batch size of the example.
- An operation that ONNX does not have, or a network that reads values with `ToArray` or `Item`, gives an error. A decision such as "if the largest value is above 1" cannot always be noticed, so compare a few outputs if your network has one.
- On a processor, ONNX Runtime was 1.2 to 3 times as fast as Grove for the pretrained networks, and the difference is larger for small ones. Use it if a finished network has to be quick.
