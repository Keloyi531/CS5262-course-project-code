# CS 5262 Project: single-image specular highlight removal in real-world dataset

### Unet
#### 1. model 1
channels: 64 → 128 → 256 → 512 → 1024

this model: `Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm -> ReLU`
classic U-Net:`Conv -> ReLU -> Conv -> ReLU`

We use a U-Net architecture with the standard encoder-decoder structure and skip connections, implemented as a padded 
U-Net variant with batch normalization and a 3-channel image reconstruction output.

#### 2. model 2
reduce number of channels
channels: 32 → 64 → 128 → 256 → 512

(1) base
(2) try alpha=.5, .8
(3) 5-fold cross validation

#### 3. model 3: remove one
`32 -> 64 -> 128 -> 256`
removed down4 and up1 compared with model 2



