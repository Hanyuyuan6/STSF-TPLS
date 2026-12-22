from pathlib import Path
from .folder_dataset import FolderSegDataset
from .specific_datasets import (
    CarvanaDataset,
    WBCDataset,
    USNerveDataset,
    VOCDataset,
    MNISTSegDataset
)
import logging

DATASET_REGISTRY = {
    'carvana': CarvanaDataset,
    'wbc': WBCDataset,
    'us_nerve': USNerveDataset,
    'voc': VOCDataset,
    'mnist': MNISTSegDataset,  # downloaded by torchvision
    'custom': FolderSegDataset,  # generic images/masks folders
}

def get_dataset(dataset_name, **kwargs):
    DatasetClass = DATASET_REGISTRY.get(dataset_name)

    if DatasetClass is None:
        logging.warning(
            f"Unknown dataset '{dataset_name}', falling back to the generic format. "
            f"Supported datasets: {list(DATASET_REGISTRY.keys())}"
        )
        DatasetClass = FolderSegDataset

    root_dir = kwargs.get('root_dir')
    if root_dir:
        kwargs['root_dir'] = Path(root_dir)

    try:
        dataset = DatasetClass(**kwargs)
        logging.info(
            f"Dataset created: {DatasetClass.__name__} "
            f"({len(dataset)} samples)"
        )
        if hasattr(dataset, 'validate'):
            if not dataset.validate():
                logging.warning("Dataset validation flagged problems, please check the data integrity")

        return dataset

    except Exception as e:
        logging.error(f"Failed to create dataset {dataset_name}: {e}")
        raise

def register_dataset(name, dataset_class):
    if name in DATASET_REGISTRY:
        logging.warning(f"Overriding an existing dataset: {name}")

    DATASET_REGISTRY[name] = dataset_class
    logging.info(f"Registered dataset: {name} -> {dataset_class.__name__}")

def list_datasets():
    return list(DATASET_REGISTRY.keys())