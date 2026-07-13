from torch.utils.data import DataLoader
from data.dataset import DementiaDataset
from data.transforms import get_transforms


def create_dataloaders(
    train_samples,
    val_samples,
    batch_size=16,
    num_workers=4
):
    train_ds = DementiaDataset(
        train_samples,
        transform = get_transforms(train=True)
    )

    val_ds = DementiaDataset(
        val_samples,
        transform=get_transforms(train=False)
    )

    # test_ds = DementiaDataset(test_samples,transform=get_transforms(train=False))
    #
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False)  #,
        # DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )

