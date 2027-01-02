# Images

## Your own images

Make one folder per class, with images inside. JPEG, PNG, WebP, GIF, BMP, TIFF, Netpbm (`.ppm`, `.pgm`, `.pbm`, `.pfm`), QOI and TGA files can be read.

```
images/
  cats/  1.png  2.png  ...
  dogs/  1.png  2.png  ...
```

```csharp
using Grove.Core;
using Grove.Data;
using Grove.IO;
using Grove.Metrics;
using Grove.Models;
using Grove.Nn;
using Grove.Optim;
using Grove.Train;

Tensor.Seed(1);
ImageFolder images = new("images");
Subset<Sample>[] parts = DatasetSplit.Random(images, new Random(1), 0.7, 0.15, 0.15);     // training, validation, test

ITransform augment = new Compose(new RandomResizedCrop(64, 64, SmallestShare: 0.5f), new RandomHorizontalFlip(), new ColorJitter(0.2f, 0.2f, 0.2f));
ITransform plain = new Resize(64, 64);
DataLoader training = new(parts[0], 32, shuffle: true, transform: augment.OnInput(), workers: 4);
DataLoader validation = new(parts[1], 32, transform: plain.OnInput(), workers: 4);
DataLoader test = new(parts[2], 32, transform: plain.OnInput(), workers: 4);

Module model = Networks.Cnn(images.Classes.Length);
Trainer trainer = new(model, new CrossEntropyLoss(), new AdamW(0.003f), new TrainingOptions {
    Epochs = 20,
    Metrics = [new Accuracy()],
    Callbacks = [new ProgressBar(), new SaveBest("best.safetensors", "accuracy", higherIsBetter: true)]
});
trainer.Fit(training, validation);

// Later, or in another program: create the same network, build its layers, and load the weights.
Module loaded = Networks.Cnn(images.Classes.Length);
loaded.Build(Tensor.Zeros(1, 3, 64, 64));
Checkpoint.Load("best.safetensors", loaded);
Trainer tester = new(loaded, new CrossEntropyLoss(), new AdamW(), new TrainingOptions { Metrics = [new Accuracy()] });
Console.WriteLine($"Test data: {tester.Test(test)}");

Tensor photo = plain.Apply(ImageFile.Read("photo.png", channels: 3), new Random());
int best = (int) tester.Predict(photo.Unsqueeze(0)).Argmax(1).Item();
Console.WriteLine(images.Classes[best]);
```

Folders inside folders work too. Choose which one names the class:

```csharp
new ImageFolder("images");                                          // farm/cats/1.jpg is "farm"
new ImageFolder("images", classOf: ImageFolder.LastFolder);         // farm/cats/1.jpg is "cats", together with city/cats
new ImageFolder("images", classOf: ImageFolder.FolderPath);         // farm/cats/1.jpg is "farm/cats"
new ImageFolder("images", classOf: path => path.Contains("cat") ? "cat" : "other");
```

If validation images have their own folder, pass `classes: training.Classes` so that both use the same numbers. `images.Skipped` lists images that were left out, for example HEIC photos. Of an animation, the first picture is used.

Any other format, such as videos, needs only a function that returns a tensor. Files are then read one by one while training:

```csharp
IDataset<string> files = new ListDataset<string>(Directory.GetFiles("scans"));
IDataset<Sample> scans = new MapDataset<string, Sample>(files, path => new Sample(ReadScan(path), Tensor.Full(ClassOf(path))));
```

**Large photos** should be shrunk only once. Only JPEG files can be read at reduced size, and WebP photos take about half as long again as JPEG photos of the same size. This writes one file and uses it again in later runs, until the images or the settings change:

```csharp
ImageFolder photos = new("images", shortSide: 96);                  // reads large JPEG files at reduced size
using PackedDataset packed = PackedDataset.Create("images.pack", photos, new ResizeShortSide(96, OnlyShrink: true).OnInput(), compact: true);
Subset<Sample>[] parts = DatasetSplit.Stratified(packed, photos.Labels, new Random(1), 0.7, 0.15, 0.15);     // keeps the mix of classes
```

Things worth knowing:

- Augmentation belongs on the training loader only. The validation loader should show the real images.
- Images are `[batch, channels, height, width]` with values from 0 to 1. Class targets are plain numbers: 0, 1, 2 and so on.
- Networks return raw scores. The losses apply softmax or sigmoid themselves.

## Moving pictures

GIF, WebP and PNG files can hold a short animation. `ImageFile.Read` gives its first picture, and `ReadAnimation` all of them:

```csharp
Animation clip = ImageFile.ReadAnimation("cat.gif", channels: 3);   // clip.Frames is [frames, 3, height, width]
float shown = clip.Seconds[0];                                      // how long the first picture is shown
Tensor input = clip.Frames.Permute(1, 0, 2, 3).Unsqueeze(0);        // [1, 3, frames, height, width], as Conv3D wants it
```

Each picture is complete, also if the file holds only the part that changed. Long animations need much memory: 500 pictures of 480 by 360 pixels take about 1 GB. Read a part, or only every few pictures:

```csharp
Animation part = ImageFile.ReadAnimation("long.gif", channels: 3, start: 100, count: 50, every: 4);
```

`part.Total` still counts all pictures in the file.

## Large and damaged files

A damaged file gives an error that names it. Because a few bytes can claim to be a huge image, `ImageFile` refuses more than 200 million pixels. The chosen pictures of an animation count together. For larger images that you trust, set the limit higher:

```csharp
ImageFile.MostPixels = 1_000_000_000;
```

HEIC photos from phones and AVIF images cannot be read. The error says so, and how to convert them.

## Scans and measurements

TIFF files from microscopes, satellites and scanners often have more than 8 bits per color, more than three channels, or several pages:

```csharp
Tensor scan = ImageFile.Read("scan.tif");                           // all channels of the first page, such as [7, height, width]
Tensor layer = ImageFile.Read("layers.tif", page: 2);               // the third page
Tensor layers = ImageFile.ReadPages("layers.tif");                  // [pages, channels, height, width], if all have the same size
```

Whole numbers are divided by the largest possible one, so values run from 0 to 1, and 16 bits keep all their steps. Signed numbers run from -1 to 1. Floats, as in some TIFF files and in PFM files, stay as they are, because heights or temperatures have no largest value. Scale them before training.

Masks can be PNG, GIF, BMP or TIFF files. `ImageFile.ReadNumbers` gives their numbers without scaling.

Strips, tiles, and files without compression or with LZW, Deflate or PackBits work. For others, such as JPEG inside TIFF, the error says what is missing.

## Starting from a pretrained network

With fewer than a few thousand images, start from a network that has already learned from many photos. Seven are available. This is what they reached on 278 photos of ants and bees, after 6 epochs at 160 by 160 pixels on a laptop CPU:

| `Pretrained.` | Best accuracy | Million weights | Training | Features |
|---|---|---|---|---|
| (from nothing) | 68.9% | 11.2 | 164 s | |
| `MobileNetV3` | 89.9% | 4.2 | 49 s | 1280 |
| `ConvNextAtto` | 95.0% | 3.4 | 66 s | 320 |
| `EfficientNetB0` | 94.1% | 4.0 | 81 s | 1280 |
| `VitTiny` | 95.0% | 5.5 | 85 s | 192 |
| `ResNet18` | 93.3% | 11.2 | 97 s | 512 |
| `ResNet34` | 94.1% | 21.3 | 176 s | 512 |
| `ResNet50` | 95.0% | 23.5 | 275 s | 2048 |

These are the best epochs on only 119 validation photos, where one photo is 0.8%. So differences of 1 or 2% mean nothing here. Compare them on your own images with `dotnet run -c Release --project Grove.Samples -- finetune <folder> 6 160 top all`. Training ResNet-50 needs several GB of memory.

```csharp
Sequential backbone = Pretrained.ResNet18(head: false, download: true);      // 512 features per image, without the last layer
backbone.FreezeUntil("stage2");                                              // the first layers stay as they are
Module model = new Sequential(backbone, new Dense(images.Classes.Length));

Callbacks = [new UnfreezeLater(3, rateScale: 0.1f, backbone["stage3"], backbone["stage4"])]     // 3 epochs only the new layer, then these too, but slowly
```

- `backbone.Until("stage3")` keeps only the first part. Add `new GlobalAvgPool()` after it. This can work better for images that look nothing like photos.
- Images go in with values from 0 to 1. The network shifts the colors itself.
- `VitTiny` needs to know the image size: `Pretrained.VitTiny(head: false, imageSize: 160)`. The others take any size from 32 pixels.
- Weights from other programs: `WeightMap.Load("file.safetensors", model, name => ...)` with a function that turns their names into yours.

## Marking objects pixel by pixel

Segmentation needs photos and one mask image for each. They belong together by name:

```csharp
MaskFolder photos = new("photos", "masks", maskEnding: "_mask");             // street.jpg and street_mask.png, the gray value of a pixel is its class
Subset<Sample>[] parts = DatasetSplit.Random(photos, new Random(1), 0.8, 0.2);
ITransform augment = new Compose(new RandomResizedCrop(192, 192, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.2f, 0.2f, 0.2f));
DataLoader training = new(parts[0], 8, shuffle: true, transform: augment.OnMask(), workers: 4);             // OnMask moves the mask along
DataLoader validation = new(parts[1], 8, transform: new Resize(192, 192).OnMask());

BackboneUNet model = UNet.On(Pretrained.ResNet18(head: false, download: true), classCount: 3);              // classes 0 to 2, where 0 is usually the background
Trainer trainer = new(model, new PixelOverlapLoss(), new AdamW(0.001f), new TrainingOptions {
    Epochs = 15, Metrics = [ConfusionMetric.MeanIou(3), ConfusionMetric.Iou(3, 1, "iou road")], Callbacks = [new ProgressBar()]
});
trainer.Fit(training, validation);
```

- `MaskKind.ObjectNumbers` is for masks with a number per object, and `MaskKind.Colors` for a color per class. Pixels with the number 255 do not count.
- `UNet.On` takes ResNet, EfficientNet, MobileNet and ConvNeXt. `new UNet(classCount)` starts from nothing.
- With `Examples` in `HtmlReport`, the report shows photo, true mask and the model's mask side by side.
- The sample `segment` marks pedestrians in 170 street photos. After 15 epochs, the mean overlap with the true masks was 73.9% from nothing and 82.2% from ResNet-18 (71.4% for the pedestrians alone).

## Finding objects

A detector draws a box around each object. The boxes can come from YOLO text files, a COCO file, or masks with a number per object:

```csharp
DetectionDataset photos = DetectionDataset.FromYolo("photos", "labels", ["cat", "dog"]);                    // or FromCoco, or FromMasks
Subset<Sample>[] parts = DatasetSplit.Random(photos, new Random(1), 0.8, 0.2);
ITransform augment = new Compose(new RandomResizedCrop(256, 256, SmallestShare: 0.4f), new RandomHorizontalFlip(), new ColorJitter(0.3f, 0.3f, 0.3f));
DataLoader training = new(parts[0], 8, shuffle: true, transform: augment.OnBoxes(), collate: Collate.Boxes, workers: 4);     // OnBoxes moves the boxes along
DataLoader validation = new(parts[1], 8, transform: new Resize(256, 256).OnBoxes(), collate: Collate.Boxes);

Sequential backbone = Pretrained.ResNet18(head: false, download: true);
backbone.FreezeUntil("stage1");
Detector model = new(backbone, photos.Classes.Length);
Trainer trainer = new(model, new DetectionLoss(), new AdamW(0.001f), new TrainingOptions {
    Epochs = 20, ClipNorm = 10, Schedule = Schedulers.WarmupCosine(0.001, 2 * training.BatchCount), Metrics = [DetectionPrecision.AtHalf(), DetectionPrecision.Strict()]
});
trainer.Fit(training, validation);

foreach (Detection found in model.Find(validation.First().Input)) {
    Console.WriteLine($"photo {found.Image}: {photos.Classes[found.Class]} {found.Score:P0} at {string.Join(", ", found.Box)}");
}
```

- `map50` counts a box as right if it overlaps the real one by half. `map` also asks for exact boxes.
- `TransformExtensions.Mosaic` sometimes joins four photos into one, which helps with small datasets.
- With `Examples` in `HtmlReport`, the report shows the photos with their boxes.
- The sample `detect` finds pedestrians after training on 136 street photos. On 34 others it reached 0.94 for `map50` and 0.49 for `map` after 20 epochs, in about 5 minutes. These photos show mostly large, clearly visible people. Small objects in crowded scenes are harder and were not tested.

## The shape of each object

`UNet` says which pixels belong to a person, but two people who touch become one area. `Detector` tells them apart, but gives only boxes. A `MaskDetector` gives a box and a mask for each object:

```csharp
DetectionDataset photos = DetectionDataset.FromMasks("photos", "masks", "person").WithMasks();              // or FromCoco(...).WithMasks()
DataLoader training = new(photos, 8, shuffle: true, transform: augment.OnBoxes(), collate: Collate.Boxes, workers: 4);      // the same as for boxes

MaskDetector model = new(new Detector(backbone, photos.Classes.Length));
Trainer trainer = new(model, new MaskDetectionLoss(), new AdamW(0.001f), new TrainingOptions {
    Epochs = 20, ClipNorm = 10, Metrics = [new OutputMetric("objects", DetectionPrecision.AtHalf()), MaskPrecision.AtHalf(), MaskPrecision.Strict()]
});
trainer.Fit(training, validation);

foreach (Detection found in model.Find(image)) {
    Console.WriteLine($"{found.Score:P0}: {found.Mask!.Sum().Item()} pixels");                             // the mask is as large as the image
}
```

The network draws 32 basic masks for the whole image, and each object says how to mix them into its own. This is the idea of YOLACT.

The samples `detect` and `detect masks` train on the same 136 street photos and are measured on the same 34 others, with 20 epochs on an i5-1135G7:

| | Boxes, half overlap | Boxes, strict | Masks, half overlap | Masks, strict | Time |
|---|---|---|---|---|---|
| `Detector` | 0.94 | 0.49 | | | 5 min |
| `MaskDetector` | 0.95 | 0.53 | 0.91 | 0.52 | 8 min |

This is one run each. With so few photos, differences of a few hundredths mean nothing.

- The outlines in COCO files work as polygons and as runs of pixels. YOLO files with boxes have no shapes.
- Each pixel belongs to only one object in the training data. Where objects overlap in a COCO file, the smaller one gets it.
- With `Examples` in `HtmlReport`, the report shows the real shapes next to those of the model. `Chart.Paint` colors any picture with object numbers.

### Counting with a U-Net

For round things that touch but do not overlap, such as cells, there is a simpler way. The network learns a third class, the border between two objects. Without the borders, the objects are separate areas that can be numbered:

```csharp
Tensor classes = ObjectNumbers.WithBorders(numbers, reach: 2);                                              // training target: 0 background, 1 inside, 2 border
Tensor areas = ObjectNumbers.Separate(answer, leastArea: 8);                                                // a number for each area in the answer of the network
int count = (int) areas.Max().Item();
```

The sample `cells` counts 4 to 14 made-up cells per image, most of which touch another one. A U-Net without borders was off by 6.5 cells on average and never right. With borders, all 100 counts were right, after 22 seconds of training. Real photos from a microscope are harder than these clean images and were not tested.

## Seeing where a model looks

A heatmap colors the parts of a photo that mattered for an answer. This helps to find models that are right for the wrong reason, for example because all photos of boats show water:

```csharp
using Grove.Diagnostics;

Tensor photo = plain.Apply(ImageFile.Read("photo.png", channels: 3), new Random());
Heatmap map = Heatmaps.GradCam(model, photo);                               // for the class with the highest score
ImageFile.WritePng("looks.png", map.Over(photo));
Heatmap dog = Heatmaps.GradCam(model, photo, classId: 1);                   // what speaks for a dog?
```

| `Heatmaps.` | Works with | Shows | Work |
|---|---|---|---|
| `GradCam` | CNNs, and less reliably transformers | regions that raised the score of a class | 1 run and 1 backward pass |
| `GradientRollout` | transformers with `PatchEmbedding` and `TransformerEncoderLayer` | patches whose attention raised the score of a class | 1 run and 1 backward pass |
| `AttentionRollout` | the same transformers | where information came from, for no class in particular | 1 run |
| `Occlusion` | every model | how far the score falls when a square is covered | 65 runs for a square photo |
| `IntegratedGradients` | every model with gradients | single pixels for and against a class | 32 runs and backward passes |

**For a CNN, start with `GradCam`. For a transformer, start with `GradientRollout`.** If a result surprises you, check it with `Occlusion`, which works in a completely different way.

| | `GradCam` | `GradientRollout` | `Occlusion` | `IntegratedGradients` | `AttentionRollout` |
|---|---|---|---|---|---|
| `ResNet18` | ![Glow over the head of the dog](../images/heatmaps/cnn-gradcam.jpg) | | ![The brightest square covers the top of the head](../images/heatmaps/cnn-occlusion.jpg) | ![Dots on the face and fur](../images/heatmaps/cnn-gradients.jpg) | |
| `VitTiny` | ![Glow in the corners of the photo, not on the dog](../images/heatmaps/vit-gradcam.jpg) | ![Glow on the forehead and nose of the dog](../images/heatmaps/vit-gradient-rollout.jpg) | ![The brightest square covers an eye](../images/heatmaps/vit-occlusion.jpg) | ![Dots on the face, the fence and the grass](../images/heatmaps/vit-gradients.jpg) | ![Glow over the face and body of the dog](../images/heatmaps/vit-rollout.jpg) |

Both networks are 97% sure of a golden retriever. Photo: [David Whelan](https://commons.wikimedia.org/wiki/File:Golden_retriever_alert_(30190754125).jpg), CC0.

A good map finds the places that the model needs. So the 20% of a photo with the highest numbers were blurred, on 13 photos. The more the score falls, the better:

| Score falls by | Random places | `GradCam` | `GradCamPlusPlus` | `LayerCam` | `EigenCam` | `AttentionRollout` | `GradientRollout` | `Occlusion` |
|---|---|---|---|---|---|---|---|---|
| `ResNet18` | 1.6 | 3.5 | 4.0 | 3.8 | 3.5 | | | 3.6 |
| `VitTiny` | 0.5 | 1.6 | 0.9 | 1.6 | 0.9 | 1.6 | 3.0 | 2.9 |

These are few photos, and 12 of them show streets with people, for whom the networks have no class. Small differences mean nothing here.

### Variations

| `Heatmaps.` | Instead of | What is different | Work |
|---|---|---|---|
| `GradCamPlusPlus` | `GradCam` | made for several objects of the class in one photo | the same |
| `LayerCam` | `GradCam` | a weight for each place. Sharper with earlier layers, such as `layer: "stage3"` | the same |
| `ScoreCam` | `GradCam` | no gradients: shows the model what each channel sees | up to 66 runs |
| `EigenCam` | `GradCam` | what stands out, for no class in particular. Poor for `VitTiny` | 1 run |
| `AttentionFlow` | `AttentionRollout` | counts narrow places between the layers. For `VitTiny`, it marked mostly the background | 1 run and a search |
| `SmoothGrad` | `IntegratedGradients` | mean over copies with noise. Shows how strongly a pixel matters, not in which direction | 25 runs and backward passes |
| `Xrai` | `IntegratedGradients` | joins the dots to regions that follow the edges | 32 runs and backward passes |
| `Rise` | `Occlusion` | random soft masks, so a smoother map | 500 runs |
| `Lime` | `Occlusion` | covers random sets of regions and fits a sum | 200 runs |
| `Shap` | `Occlusion` | uncovers regions in random orders. The parts add up to the whole score | about 240 runs |

`IntegratedGradients` starts from black, so black parts of a photo count nothing. `baseline: Baselines.Blurred(photo)` or `Baselines.Noise(photo, random)` changes that. `cover: Cover.Blur` lets `Occlusion`, `Rise`, `Lime` and `Shap` blur the covered parts instead of filling them with one color.

Models with other outputs need a function that returns the score to explain:

```csharp
Detection found = detector.Find(photo.Unsqueeze(0))[0];
Heatmaps.GradCam(detector, photo, detector.ScoreOf(photo, found));          // one box
Heatmaps.GradCam(siglip, photo, siglip.ScoreOf(tokens));                    // how well a text fits
Heatmaps.AttentionRollout(siglip, photo, siglip.EmbedImages);
Heatmaps.Occlusion(own, photo, image => own.Forward(image).Slice(1, 0, 1).Reshape(1));     // anything else
```

- A heatmap shows what influenced a score. It does not prove that the model has a good reason, and it does not say whether the answer is right.
- `GradCam` chooses the layer itself. For a model of your own, name one if needed: `layer: "stage3"`. Earlier layers give finer but less meaningful maps. For a transformer with a class token, do not name the last layer, because its patches no longer matter.
- `IntegratedGradients` looks like scattered dots on real photos. That is normal. To see regions, take another method.
- For segmentation networks, the map explains all pixels of the class together.
- Colors can be compared within one map, but not between two.
- The sample `heatmap` draws the main ones for a photo: `dotnet run -c Release --project Grove.Samples -- heatmap photo.jpg vit`. With `heatmap photo.jpg vit best all`, it draws the variations too, which takes 2 to 3 minutes.
