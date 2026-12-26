# interactive-colorization

Colours black-and-white photos, and lets you correct it. A neural network makes a first guess; click anywhere, pick one of the colours it suggests for that spot, and it repaints the rest to match. Written in PyTorch, trained from scratch on a laptop, with a browser demo that runs on your own computer.

![The demo: a temple coloured with nine clicks](docs/demo.png)

## Quick start

```bash
pip install -r requirements.txt
python3 app.py                                   # then open http://127.0.0.1:8000
```

The trained model (16 MB) is included. On the command line:

```bash
python3 run.py samples/temple.jpg --hint 0.75,0.12,#c9dcf2 --hint 0.3,0.43,#8c2f28 --out temple_color.png
```

And in your own code:

```python
import numpy as np
from PIL import Image
from colorize.checkpoint import Predictor
from colorize.photo import Painter

painter = Painter(Predictor.load("weights/ours.pt"))
photo = np.array(Image.open("samples/temple.jpg"))
picture = painter.colorize(photo)                                # any size, grey or colour
palette = painter.suggest(photo, x=0.75, y=0.12)                 # likely colours for one spot
better = painter.colorize(photo, hints=[(0.75, 0.12, *palette[3][:2])], vividness=0.6)
```

## Results

On 7,805 test photos from Tiny ImageNet that were used neither for training nor for choosing any setting. The four networks had the same data, number of epochs and optimiser.

| Method | PSNR (dB) | SSIM | Colour error | Colourfulness | Judge is right |
|---|---|---|---|---|---|
| No colour at all | 22.85 ± 0.13 | 0.931 ± 0.002 | 11.56 ± 0.11 | 0.0 ± 0.0 | 33.3 ± 1.1% |
| CNN, mean squared error | 23.63 ± 0.10 | 0.935 ± 0.001 | 10.73 ± 0.09 | 22.2 ± 0.2 | 40.2 ± 1.1% |
| U-Net, mean squared error | 23.59 ± 0.10 | 0.935 ± 0.001 | 10.76 ± 0.09 | 22.3 ± 0.2 | 39.9 ± 1.1% |
| This network, mean squared error | 23.60 ± 0.10 | 0.937 ± 0.001 | 11.01 ± 0.09 | 20.7 ± 0.2 | 38.4 ± 1.0% |
| This network, colour bins, cautious | 23.61 ± 0.12 | 0.935 ± 0.001 | 10.55 ± 0.10 | 11.2 ± 0.2 | 37.5 ± 1.0% |
| **This network, colour bins, default** | **22.34 ± 0.10** | **0.923 ± 0.002** | **11.93 ± 0.12** | **36.3 ± 0.4** | **39.9 ± 1.1%** |
| Original photo | 100.00 ± 0.00 | 1.000 ± 0.000 | 0.00 ± 0.00 | 40.4 ± 0.5 | 59.8 ± 1.1% |

Colour error is the mean CIEDE2000 difference: about 1 is just noticeable, 10 is plain at a glance. Colourfulness follows Hasler and Süsstrunk. The judge is a separate network, trained on real colour photos, that has to say which of 200 things is in the picture. The ± is half of a 95% interval over photos.

What this says, good and bad:

- **On its own, the new network is not more accurate.** A small CNN has the higher PSNR, and the judge recognises as much in its pictures. PSNR rewards caution so much that even no colour at all beats it, 22.85 against 22.34 dB.
- **It is much closer to how colourful photos are,** 36 against 40 for real ones, where the networks trained on squared error reach 21 to 22. The price is that it is sometimes plainly wrong, like the orange sky behind the temple below.
- **The skip connections of the U-Net made no difference** here, probably because the fine detail they carry is in the lightness, which is known anyway.
- **Hints are where it pays off.** A wrong guess takes one click to correct. Ten hints halve the colour error, and the version with colour bins makes better use of them than the one trained on squared error.

With a few hints, taken from the true photo at random places (the two baselines cannot use any):

| Hints | 0 | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Mean squared error, PSNR (dB) | 23.6 | 25.2 | 25.8 | 26.7 | 27.1 | 27.8 | 29.5 |
| Mean squared error, colour error | 11.0 | 8.8 | 8.1 | 7.2 | 6.7 | 6.2 | 5.3 |
| **Colour bins, PSNR (dB)** | 22.3 | 24.7 | 25.6 | 26.9 | 28.0 | 29.1 | 30.5 |
| **Colour bins, colour error** | 11.9 | 8.9 | 8.0 | 6.8 | 6.0 | 5.2 | 4.5 |

![Grey input, four methods, hints, and the original, for two photos](docs/examples.png)

These are the two sample photos in `samples/`, which are not part of the training data, coloured at full size. The hints are the photo's true colour at ten random places, marked with dots. `python3 scripts/examples.py` draws the figure, once all four networks are trained.

## How it works

```
photo -> lightness -> small copy -> network -> a probability for each of 261 colours, per pixel -> one colour -> scaled up along the edges -> result
                          ^
                    colour hints
```

- **Colours as classes.** A car may be red or blue. A network trained to be right on average answers grey-brown. Here it gives a probability to each of 261 colours, so it can say "red or blue", and the decoder commits to one. The idea is from Zhang, Isola and Efros (2016).
- **One knob for vividness.** Rare, vivid colours count for more in training, or they would be ignored. That makes the output lean towards them, by a factor that is known exactly. Taking back part of it gives every balance between safe and vivid from one trained network.
- **Hints in training.** The network sees between 0 and 40 patches of true colour with each photo, so it learns both to work alone and to spread a hint to the things it belongs to.
- **Any size.** The network works on a small copy. The colours are scaled up with a guided filter that follows the edges of the full-size lightness, so they bleed much less than with plain scaling.

| File | What it does |
|---|---|
| `colorize/color.py` | sRGB, Lab and the CIEDE2000 colour difference, checked against published values. |
| `colorize/bins.py`, `hints.py` | The colour classes, their decoding and suggestions; simulated and real hints. |
| `colorize/model.py` | The network (7.8 million parameters, a U-Net with self-attention) and the two baselines. |
| `colorize/photo.py` | Photos of any size. |
| `colorize/metrics.py` | Scores, with checks against the mistake below. |
| `app.py`, `web/` | The demo. It only answers to your own computer, and photos are kept in memory. |

To train everything again, unpack [Tiny ImageNet](http://cs231n.stanford.edu/tiny-imagenet-200.zip), then run `train.py` for each model, `train_classifier.py` and `evaluate.py`. On an Apple M3 Pro that took about 6 hours.

## Three bugs worth knowing about

- **A score that is 48 dB too high.** Scoring images in [0, 1] with a peak value of 255 adds 20·log10(255) = 48.13 dB to every PSNR and pushes SSIM towards 1. If a colorizer reports more than 50 dB, look there first: printing a grey photo already scores 71 dB here. The functions in `metrics.py` refuse images in the wrong range.
- **Everything turns red.** Lab colours can be negative. Squeezed into unsigned 8-bit numbers they wrap round, and whole pictures come out red. All colour maths here stays in floating point.
- **A model that paints everything sepia.** I stored weights in half precision, where the largest number is 65,504. One layer's running variance was larger, was saved as infinity, and the loaded model gave every pixel the same colour, without any error. The variances now stay in full precision, saving checks for infinities, and a test covers it. (The released file was repaired by measuring those 64 values again on the training photos. At full vividness it scores 21.23 dB on the tuning photos, against 21.19 dB logged in training.)

## Limits

- **It guesses.** Nothing in a grey photo says what colour a dress was. Do not use the result as evidence of what something looked like.
- **Trained on 64 pixel images,** for ten epochs on one laptop. Larger models trained on millions of photos give better first guesses. People and their skin tones were not checked separately.
- **Small things share a colour with their surroundings,** and some colour still leaks past edges, as around the temple above, because the network works on a copy about 64 pixels high. More hints help only so far.
- **No single score settles it.** A dull, safe picture has the better PSNR, a vivid, plausible one looks better. That is why the table has five columns.

## Background

This grew out of a two-person course project on colouring photos with a CNN and a U-Net. It is an independent rewrite: new code, a different method, and the two course-style networks trained again here as baselines.

- Zhang, Isola and Efros, "Colorful Image Colorization", ECCV 2016.
- Zhang et al., "Real-Time User-Guided Image Colorization with Learned Deep Priors", SIGGRAPH 2017.
- He and Sun, "Fast Guided Filter", 2015.
- Sharma, Wu and Dalal, "The CIEDE2000 Color-Difference Formula", 2005.

The sample photos, shown in both figures, are by danielbuechele and vultilion and licensed [CC BY 2.0](samples/README.md). Tiny ImageNet is not included here.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, for the code and the trained model. See [LICENSE](LICENSE).
