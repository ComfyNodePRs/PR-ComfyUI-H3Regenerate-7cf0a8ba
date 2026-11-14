# Third-party notices

## Comfyui_Minimax_h3_latent_Upscaler

`upscaler_2d.py` reimplements the `2d_conv_v1` network layout, its Fourier
scale/sharpness embedding and its latent normalization from
https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (checked at
commit `f34cadb`). `tests/test_upscaler_2d.py` compares the output with that
implementation.

```
MIT License

Copyright (c) 2026 LBH-123-AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

No code is taken from ComfyUI-DaSiWa-Nodes (GPLv3). Its H3 Hi-Res Regenerate
node was read for the recipe's published parameters only.
