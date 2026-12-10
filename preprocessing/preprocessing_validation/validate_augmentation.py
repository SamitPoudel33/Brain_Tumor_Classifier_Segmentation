from torchvision import transforms
from preprocessing.classifier_preprocessing import get_train_transform, get_eval_transform
from .common import parse_image_arg, load_image, save_comparison

args = parse_image_arg("Validate training-only random augmentation")
image = load_image(args.image)
train_pipeline = get_train_transform()
# Keep preprocessing and random augmentation, but omit ToTensor and Normalize.
augment_only_pipeline = transforms.Compose(train_pipeline.transforms[:-2])
before = get_eval_transform().transforms[0](image)
sample1 = augment_only_pipeline(image)
sample2 = augment_only_pipeline(image)
save_comparison([("Before augmentation", before), ("Augmented sample 1", sample1),
                 ("Augmented sample 2", sample2)],
                args.output_dir, "07_augmentation.png",
                "Stage 7 - Training-only random augmentation")
print("The two augmented samples can differ because augmentation is random.")
