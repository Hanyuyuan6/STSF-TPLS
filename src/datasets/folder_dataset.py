from .base_dataset import BaseSegmentationDataset
from pathlib import Path
from PIL import Image
import logging



class FolderSegDataset(BaseSegmentationDataset):
    """
    Generic folder-structured dataset, for the standard images/masks directory layout
    """

    def _scan_samples(self):
        split_dir = self.root_dir / self.mode
        img_dir = split_dir / 'images'
        msk_dir = split_dir / 'masks'

        if not img_dir.exists():
            raise RuntimeError(f"Image directory does not exist: {img_dir}")
        if not msk_dir.exists():
            raise RuntimeError(f"Mask directory does not exist: {msk_dir}")

        image_extensions = ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']
        mask_extensions = ['.png', '.gif', '.jpg', '.jpeg', '.tif', '.tiff']

        img_files = []
        for ext in image_extensions:
            img_files.extend(img_dir.glob(f'*{ext}'))
            img_files.extend(img_dir.glob(f'*{ext.upper()}'))

        img_files = sorted(set(img_files))

        pairs = []
        missing_masks = []

        for img_path in img_files:
            mask_found = False

            for ext in mask_extensions:
                # rule 1: the mask file has the same name as the image, only the extension differs
                msk_path = msk_dir / (img_path.stem + ext)
                if msk_path.exists():
                    pairs.append((img_path, msk_path))
                    mask_found = True
                    break

                # rule 2: the mask file name carries a "_mask" suffix
                msk_path = msk_dir / (img_path.stem + '_mask' + ext)
                if msk_path.exists():
                    pairs.append((img_path, msk_path))
                    mask_found = True
                    break

            if not mask_found:
                missing_masks.append(img_path.name)

        if missing_masks:
            logging.warning(f"Found {len(missing_masks)} images with no matching mask")
            if len(missing_masks) <= 10:
                for name in missing_masks:
                    logging.debug(f"  missing mask: {name}")

        if len(pairs) == 0:
            raise RuntimeError(f"No valid image-mask pair found in {split_dir}")

        logging.info(f"Dataset {self.root_dir.name}: found {len(pairs)} {self.mode} pairs")
        return pairs

    def _load_pair(self, idx):
        img_path, msk_path = self.samples[idx]

        try:
            img = Image.open(img_path).convert('L')

            msk = Image.open(msk_path)
            if msk.mode != 'L':
                msk = msk.convert('L')

            return img, msk

        except Exception as e:
            logging.error(f"Load failed - image: {img_path}, mask: {msk_path}")
            raise e
