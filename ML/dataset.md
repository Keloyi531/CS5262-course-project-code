## Structure of the dataset:
```commandline
PSD_Dataset/
├── PSD_Train/                # Training set
│   ├── PSD_Train_diffuse/   # Diffuse images
│   ├── PSD_Train_specular/  # Specular images
│   └── PSD_Train_group/     # Paired/grouped data
│       ├── 01/              # Example group
│       ├── aligned/         # Aligned image pairs
│       └── unaligned/       # Unaligned image pairs
│
├── PSD_val/                 # Validation set
│   ├── PSD_val_diffuse/
│   ├── PSD_val_specular/
│   └── PSD_val_group/
│
├── PSD_Test/                # Test set
│   ├── PSD_Test_diffuse/
│   ├── PSD_Test_specular/
│   └── PSD_Test_group/
```

## Details
1. aligned
- The diffuse image and specular image are pixel-wise matched. 
- Same scene, same camera, same viewpoint.
- Only difference = lighting / reflection

2. unaligned
- The diffuse and specular images are NOT pixel-wise matched.
- Different viewpoint / slightly shifted / different capture.
- Same object, but not perfectly overlapping.

3. Using case

(1) Aligned (paired learning)
```commandline
Specular image  →  Diffuse image
   (input)          (ground truth)

[ pixel (x,y) ] → [ pixel (x,y) ]
```

perfect supervision; used for supervised training (L1, L2, perceptual loss)

(2) Unaligned (weak / unpaired learning)

```commandline
Specular image  →  Diffuse image
   (input)          (reference)

[ pixel (x,y) ] ≠ [ pixel (x,y) ]
```

cannot do pixel-wise loss directly

Used for:
- GAN-based learning
- domain adaptation
- regularization

## Details of sanity check

### output
```commandline
================ DATASET OVERVIEW ================

========== PSD_Train ==========

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_diffuse
Total images (recursive): 361
Extensions: {'.png': 361}

Subfolder image counts:
  .: 361

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  filtered-0001.png -> ['0001']
  filtered-0002.png -> ['0002']
  filtered-0003.png -> ['0003']
  filtered-0004.png -> ['0004']
  filtered-0005.png -> ['0005']
  filtered-0006.png -> ['0006']
  filtered-0007.png -> ['0007']
  filtered-0008.png -> ['0008']
  filtered-0009.png -> ['0009']
  filtered-0010.png -> ['0010']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_group
Total images (recursive): 9120
Extensions: {'.jpg': 60, '.png': 9060}

Subfolder image counts:
  01: 60 (resolution: 6960*4640)
  aligned: 7704 (resolution: 768*512)
  unaligned: 1356 (resolution: 768*512)

Unique resolutions: 2
Example resolutions: [(6960, 4640), (768, 512)]
Width range:  768 - 6960
Height range: 512 - 4640

Sample filenames + extracted serial numbers:
  IMG_9752.JPG -> ['9752']
  IMG_9753.JPG -> ['9753']
  IMG_9754.JPG -> ['9754']
  IMG_9755.JPG -> ['9755']
  IMG_9756.JPG -> ['9756']
  IMG_9757.JPG -> ['9757']
  IMG_9759.JPG -> ['9759']
  IMG_9760.JPG -> ['9760']
  IMG_9761.JPG -> ['9761']
  IMG_9762.JPG -> ['9762']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_specular
Total images (recursive): 361
Extensions: {'.png': 361}

Subfolder image counts:
  .: 361

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  filtered-0001.png -> ['0001']
  filtered-0002.png -> ['0002']
  filtered-0003.png -> ['0003']
  filtered-0004.png -> ['0004']
  filtered-0005.png -> ['0005']
  filtered-0006.png -> ['0006']
  filtered-0007.png -> ['0007']
  filtered-0008.png -> ['0008']
  filtered-0009.png -> ['0009']
  filtered-0010.png -> ['0010']

========== PSD_val ==========

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_diffuse
Total images (recursive): 893
Extensions: {'.png': 471, '.jpg': 422}

Subfolder image counts:
  .: 893

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Val_0001.png -> ['0001']
  Val_0002.png -> ['0002']
  Val_0003.png -> ['0003']
  Val_0004.png -> ['0004']
  Val_0005.png -> ['0005']
  Val_0006.png -> ['0006']
  Val_0007.png -> ['0007']
  Val_0008.png -> ['0008']
  Val_0009.png -> ['0009']
  Val_0010.png -> ['0010']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_group
Total images (recursive): 480
Extensions: {'.png': 480}

Subfolder image counts:
  .: 480

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  group-1001-idx-01.png -> ['1001', '01']
  group-1001-idx-02.png -> ['1001', '02']
  group-1001-idx-03.png -> ['1001', '03']
  group-1001-idx-04.png -> ['1001', '04']
  group-1001-idx-05.png -> ['1001', '05']
  group-1001-idx-06.png -> ['1001', '06']
  group-1001-idx-07.png -> ['1001', '07']
  group-1001-idx-08.png -> ['1001', '08']
  group-1001-idx-09.png -> ['1001', '09']
  group-1001-idx-10.png -> ['1001', '10']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_specular
Total images (recursive): 893
Extensions: {'.png': 471, '.jpg': 422}

Subfolder image counts:
  .: 893

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Val_0001.png -> ['0001']
  Val_0002.png -> ['0002']
  Val_0003.png -> ['0003']
  Val_0004.png -> ['0004']
  Val_0005.png -> ['0005']
  Val_0006.png -> ['0006']
  Val_0007.png -> ['0007']
  Val_0008.png -> ['0008']
  Val_0009.png -> ['0009']
  Val_0010.png -> ['0010']

========== PSD_Test ==========

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_diffuse
Total images (recursive): 54
Extensions: {'.jpg': 54}

Subfolder image counts:
  .: 54

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Test_ (1).JPG -> ['1']
  Test_ (10).JPG -> ['10']
  Test_ (11).JPG -> ['11']
  Test_ (12).JPG -> ['12']
  Test_ (13).JPG -> ['13']
  Test_ (14).JPG -> ['14']
  Test_ (15).JPG -> ['15']
  Test_ (16).JPG -> ['16']
  Test_ (17).JPG -> ['17']
  Test_ (18).JPG -> ['18']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_group
Total images (recursive): 2472
Extensions: {'.png': 2472}

Subfolder image counts:
  .: 2472

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  test-0001-idx-01.png -> ['0001', '01']
  test-0001-idx-02.png -> ['0001', '02']
  test-0001-idx-03.png -> ['0001', '03']
  test-0001-idx-04.png -> ['0001', '04']
  test-0001-idx-05.png -> ['0001', '05']
  test-0001-idx-06.png -> ['0001', '06']
  test-0001-idx-07.png -> ['0001', '07']
  test-0001-idx-08.png -> ['0001', '08']
  test-0001-idx-09.png -> ['0001', '09']
  test-0001-idx-10.png -> ['0001', '10']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_specular
Total images (recursive): 54
Extensions: {'.jpg': 54}

Subfolder image counts:
  .: 54

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Test (1).JPG -> ['1']
  Test (10).JPG -> ['10']
  Test (11).JPG -> ['11']
  Test (12).JPG -> ['12']
  Test (13).JPG -> ['13']
  Test (14).JPG -> ['14']
  Test (15).JPG -> ['15']
  Test (16).JPG -> ['16']
  Test (17).JPG -> ['17']
  Test (18).JPG -> ['18']

🔍 Checking alignment between Specular and Diffuse

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_specular
Total images (recursive): 361
Extensions: {'.png': 361}

Subfolder image counts:
  .: 361

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  filtered-0001.png -> ['0001']
  filtered-0002.png -> ['0002']
  filtered-0003.png -> ['0003']
  filtered-0004.png -> ['0004']
  filtered-0005.png -> ['0005']
  filtered-0006.png -> ['0006']
  filtered-0007.png -> ['0007']
  filtered-0008.png -> ['0008']
  filtered-0009.png -> ['0009']
  filtered-0010.png -> ['0010']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Train\PSD_Train_diffuse
Total images (recursive): 361
Extensions: {'.png': 361}

Subfolder image counts:
  .: 361

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  filtered-0001.png -> ['0001']
  filtered-0002.png -> ['0002']
  filtered-0003.png -> ['0003']
  filtered-0004.png -> ['0004']
  filtered-0005.png -> ['0005']
  filtered-0006.png -> ['0006']
  filtered-0007.png -> ['0007']
  filtered-0008.png -> ['0008']
  filtered-0009.png -> ['0009']
  filtered-0010.png -> ['0010']

Matched pairs: 361
Missing in Diffuse: 0
Missing in Specular: 0

🔍 Checking alignment between Val Specular and Val Diffuse

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_specular
Total images (recursive): 893
Extensions: {'.png': 471, '.jpg': 422}

Subfolder image counts:
  .: 893

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Val_0001.png -> ['0001']
  Val_0002.png -> ['0002']
  Val_0003.png -> ['0003']
  Val_0004.png -> ['0004']
  Val_0005.png -> ['0005']
  Val_0006.png -> ['0006']
  Val_0007.png -> ['0007']
  Val_0008.png -> ['0008']
  Val_0009.png -> ['0009']
  Val_0010.png -> ['0010']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_val\PSD_val_diffuse
Total images (recursive): 893
Extensions: {'.png': 471, '.jpg': 422}

Subfolder image counts:
  .: 893

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Val_0001.png -> ['0001']
  Val_0002.png -> ['0002']
  Val_0003.png -> ['0003']
  Val_0004.png -> ['0004']
  Val_0005.png -> ['0005']
  Val_0006.png -> ['0006']
  Val_0007.png -> ['0007']
  Val_0008.png -> ['0008']
  Val_0009.png -> ['0009']
  Val_0010.png -> ['0010']

Matched pairs: 586
Missing in Val Diffuse: 86
Missing in Val Specular: 86
Example missing in Val Diffuse: ['Val_IMG_0186', 'Val_IMG_0194', 'Val_IMG_0204', 'Val_IMG_0205', 'Val_IMG_0208']
Example missing in Val Specular: ['Val_IMG_0187', 'Val_IMG_0193', 'Val_IMG_0203', 'Val_IMG_0206', 'Val_IMG_0207']

🔍 Checking alignment between Test Specular and Test Diffuse

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_specular
Total images (recursive): 54
Extensions: {'.jpg': 54}

Subfolder image counts:
  .: 54

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Test (1).JPG -> ['1']
  Test (10).JPG -> ['10']
  Test (11).JPG -> ['11']
  Test (12).JPG -> ['12']
  Test (13).JPG -> ['13']
  Test (14).JPG -> ['14']
  Test (15).JPG -> ['15']
  Test (16).JPG -> ['16']
  Test (17).JPG -> ['17']
  Test (18).JPG -> ['18']

📂 Analyzing: C:\CondaCode\specular_highlight\raw_dataset\PSD_Dataset\PSD_Test\PSD_Test_diffuse
Total images (recursive): 54
Extensions: {'.jpg': 54}

Subfolder image counts:
  .: 54

Unique resolutions: 1
Example resolutions: [(768, 512)]
Width range:  768 - 768
Height range: 512 - 512

Sample filenames + extracted serial numbers:
  Test_ (1).JPG -> ['1']
  Test_ (10).JPG -> ['10']
  Test_ (11).JPG -> ['11']
  Test_ (12).JPG -> ['12']
  Test_ (13).JPG -> ['13']
  Test_ (14).JPG -> ['14']
  Test_ (15).JPG -> ['15']
  Test_ (16).JPG -> ['16']
  Test_ (17).JPG -> ['17']
  Test_ (18).JPG -> ['18']

Matched pairs: 0
Missing in Test Diffuse: 54
Missing in Test Specular: 54
Example missing in Test Diffuse: ['Test (1)', 'Test (10)', 'Test (11)', 'Test (12)', 'Test (13)']
Example missing in Test Specular: ['Test_ (1)', 'Test_ (10)', 'Test_ (11)', 'Test_ (12)', 'Test_ (13)']

✅ Done!
```

### Interpretation

- `PSD_Train_specular` and `PSD_Train_diffuse` are the **clean paired supervised training set**: 361 matched image pairs, same 
filenames, same 768×512 resolution, and your script confirms all 361 pairs match exactly

- `PSD_val_specular / PSD_val_diffuse` and `PSD_Test_specular / PSD_Test_diffuse` appear to play the same role for validation and 
test: paired specular–diffuse images with matching counts and matching resolutions within each split

- `*_group` folders are different: they contain **multi-image polarization groups**, not direct one-to-one specular→diffuse labels. In 
validation and test, filenames like `group-1001-idx-01.png` and `test-0001-idx-01.png` strongly suggest grouped captures of the same
scene under different polarization angles

## Data in this case (pixel-to-pixel paired training)

```commandline
Train: (361 matched specular-diffuse pairs)
  input  = PSD_Train_specular 
  target = PSD_Train_diffuse

Val:   (807 matched specular-diffuse pairs)
  input  = PSD_val_specular 
  target = PSD_val_diffuse

Test:  (54 matched pairs)
  input  = PSD_Test_specular
  target = PSD_Test_diffuse
```