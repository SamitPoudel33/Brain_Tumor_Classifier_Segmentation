BRAIN MRI CLASSIFIER - INDIVIDUAL PREPROCESSING VALIDATION

Keep your existing src/classifier_preprocessing.py. These scripts import its
functions, so the main preprocessing implementation remains the single source
of truth and the validation code does not create a second implementation.

PLACE THIS FOLDER IN YOUR PROJECT ROOT:
classifier1/
    src/classifier_preprocessing.py
    preprocessing_validation/
        __init__.py
        common.py
        validate_grayscale.py
        validate_crop.py
        validate_intensity.py
        validate_padding.py
        validate_resize.py
        validate_rgb.py
        validate_augmentation.py
        validate_tensor.py
        validate_inference.py

Install Matplotlib if needed:
    pip install matplotlib

Run commands FROM THE PROJECT ROOT. Replace the sample image path with a
real image path from your dataset:

    python -m preprocessing_validation.validate_grayscale --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_crop --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_intensity --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_padding --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_resize --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_rgb --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_augmentation --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_tensor --image "data/cleaned/testing/glioma/Te-gl_001.jpg"
    python -m preprocessing_validation.validate_inference --image "data/cleaned/testing/glioma/Te-gl_001.jpg"

Figures and reports are saved in:
    outputs/preprocessing_validation/

WHAT EACH VALIDATOR SHOWS
1. Grayscale: original image beside grayscale output.
2. Cropping: detected bounding box in red beside the cropped region.
3. Intensity normalization: cropped image before and after percentile scaling.
4. Padding: normalized image before and after symmetric black padding.
5. Resize: square image before and after resize to 224 x 224.
6. RGB: resized grayscale beside the three-channel RGB image.
7. Augmentation: deterministic image beside two random training augmentations.
8. Tensor/normalization: tensor shape, dtype, finite-value check and value statistics.
9. Inference: confirms prepare_upload produces [1, 3, 224, 224] and matches
   the deterministic evaluation transform.

IMPORTANT
- Random augmentation is used only for training, not validation/testing/inference.
- ImageNet normalization can produce negative values; this is expected.
- Your crop method is threshold-based foreground detection. It finds a bounding
  rectangle around pixels above the threshold; it is not a medical brain
  segmentation model and may include non-brain bright structures.
- The validators display the operations implemented in your current main script.
