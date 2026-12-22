import albumentations as A
from albumentations.pytorch import ToTensorV2


import albumentations as A
from albumentations.pytorch import ToTensorV2


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def create_train_transform(
    image_size: int = 224,
    seed: int = 42,
) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ],
        seed=seed,
    )


def create_val_transform(
    image_size: int = 224,
) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ],
    )
