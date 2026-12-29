import os
from torch.utils.data import Dataset, DataLoader
from groundingdino.util.base_api import preprocess_caption
from groundingdino.util.img_read import load_image
from utils.processor import DataProcessor


def collate_fn(batch):
    # Group all queries for a single image. Their density maps share a canvas.
    ((image, captions, shape, pairs, densities),) = batch
    return image.unsqueeze(0), [captions], [shape], [pairs], densities


def get_loader(processor: DataProcessor, split, density_dir=None):
    dataset = Rec8KDataset(processor, split, density_dir=density_dir)
    return DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)


class Rec8KDataset(Dataset):
    def __init__(self, processor: DataProcessor, split, density_dir=None):
        """
        Args:
            processor: DataProcessor instance
            split: dataset split ('val', 'test')
            density_dir: directory of REC-8K density maps (optional; defaults to
                         REC8K_DENSITY_DIR or <data_root>/density_maps)
        """
        self.processor = processor
        self.split = split

        split_set_tuples = processor.get_img_ids_for_split(split)  # list of (img_id, cap)
        env_density = os.environ.get("REC8K_DENSITY_DIR", "").strip()
        self.density_dir = (
            density_dir or env_density or os.path.join(processor.get_image_path(), "density_maps")
        )
        split_dict = {}
        for img_id, cap in split_set_tuples:
            if img_id in split_dict:
                split_dict[img_id].append(cap)
            else:
                split_dict[img_id] = [cap]

        self.img_ids = list(split_dict.keys())
        self.labels = [list(split_dict[img_id]) for img_id in self.img_ids]  # list of list of caps

        self.img_cap_tuples = []
        for i, (img_id, caps) in enumerate(zip(self.img_ids, self.labels)):
            img_cap_tuple = [(img_id, cap) for cap in caps]
            self.img_cap_tuples.append(img_cap_tuple)
            for j, cap in enumerate(caps):
                text_prompt = processor.get_prompt_for_image((img_id, cap))[0]
                self.labels[i][j] = preprocess_caption(caption=text_prompt)

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        density_dir = os.path.join(self.density_dir, self.img_ids[idx][:-4])

        img_path = self.processor.get_image_path()
        img_file = os.path.join(img_path, self.img_ids[idx])

        label = self.labels[idx]  # list of caps for same image

        image_source, image, density_maps = load_image(img_file, density_dir, label)
        h, w, _ = image_source.shape
        img_cap_tuple = self.img_cap_tuples[idx]  # list of tuples (img_id, cap) for same image

        return image, label, (h, w), img_cap_tuple, density_maps
