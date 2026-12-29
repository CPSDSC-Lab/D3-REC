"""
FSC-147 dataset
The exemplar boxes are sampled and resized to the same size
"""

from torch.utils.data import Dataset
import os
from PIL import Image, ImageOps
import json
import torch
import numpy as np
from torchvision.transforms import transforms
import torchvision.transforms as T


def get_image_classes(class_file):
    class_dict = dict()
    with open(class_file, "r") as f:
        classes = [line.split("\t") for line in f.readlines()]

    for entry in classes:
        class_dict[entry[0]] = entry[1]

    return class_dict


def batch_collate_fn(batch):
    batch = list(zip(*batch))
    batch[0], scale_embedding, batch[2] = batch_padding(batch[0], batch[2])
    patches = torch.stack(batch[1], dim=0)
    batch[1] = {"patches": patches, "scale_embedding": scale_embedding.long()}
    b, c, h, w = batch[0].shape
    b3 = torch.stack(batch[3], dim=0)
    batch[3] = torch.cat([b3[:, :, 0], b3[:, :, 2]], dim=-1)
    batch[3][:, :, [0, 2]] = batch[3][:, :, [0, 2]] / w
    batch[3][:, :, [1, 3]] = batch[3][:, :, [1, 3]] / h
    batch[4] = list(batch[4])
    return tuple(batch)


def _max_by_axis(the_list):
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def batch_padding(tensor_list, target_dict):
    if tensor_list[0].ndim == 3:
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        batch_shape = [len(tensor_list)] + max_size
        density_shape = [len(tensor_list)] + [1, max_size[1], max_size[2]]
        b, c, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        density_map = torch.zeros(density_shape, dtype=dtype, device=device)
        pt_map = torch.zeros(density_shape, dtype=dtype, device=device)
        gtcount = []
        scale_embedding = []
        points = []
        for idx, package in enumerate(zip(tensor_list, tensor, density_map, pt_map)):
            img, pad_img, pad_density, pad_pt_map = package
            pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
            pad_density[:, : img.shape[1], : img.shape[2]].copy_(target_dict[idx]["density_map"])
            pad_pt_map[:, : img.shape[1], : img.shape[2]].copy_(target_dict[idx]["pt_map"])
            gtcount.append(target_dict[idx]["gtcount"])
            scale_embedding.append(target_dict[idx]["scale_embedding"])
            points.append(target_dict[idx]["points"])
        target = {
            "density_map": density_map,
            "pt_map": pt_map,
            "gtcount": torch.tensor(gtcount),
            "points": points,
        }
    else:
        raise ValueError("not supported")
    return tensor, torch.stack(scale_embedding), target


class FSC147Dataset(Dataset):
    def __init__(
        self,
        data_dir,
        data_list,
        scaling,
        box_number=3,
        scale_number=1,
        min_size=384,
        max_size=1584,
        main_transform=None,
        query_transform=None,
    ):
        self.data_dir = data_dir
        if isinstance(data_list, (list, tuple)):
            self.data_list = [[name] if isinstance(name, str) else list(name) for name in data_list]
        else:
            self.data_list = [name.split("\t") for name in open(data_list).read().splitlines()]
        self.scaling = scaling
        self.box_number = box_number
        self.scale_number = scale_number
        self.main_transform = main_transform
        self.query_transform = query_transform
        self.min_size = min_size
        self.max_size = max_size
        # load annotations for the entire dataset
        annotation_file = os.path.join(self.data_dir, "annotation_FSC147_384.json")
        image_classes_file = os.path.join(self.data_dir, "ImageClasses_FSC147.txt")
        image_classes_file_d = os.path.join(self.data_dir, "FSC-147-D.json")
        self.image_classes = get_image_classes(image_classes_file)
        with open(annotation_file) as f:
            self.annotations = json.load(f)
        if os.path.exists(image_classes_file_d):
            with open(image_classes_file_d, "r") as f:
                self.image_classes_d = json.load(f)
        else:
            self.image_classes_d = None

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        file_name = self.data_list[idx][0]

        image_path = os.path.join(self.data_dir, "images_384_VarV2/" + file_name)
        density_path = os.path.join(
            self.data_dir, "gt_density_map_adaptive_384_VarV2/" + file_name.replace("jpg", "npy")
        )

        image_source = Image.open(image_path).convert("RGB")
        img = ImageOps.exif_transpose(image_source)

        img_info = self.annotations[file_name]
        if self.image_classes_d is not None and file_name in self.image_classes_d:
            target_class = self.image_classes_d[file_name]["text_description"].replace("the ", "") + "."
        else:
            target_class = self.image_classes.get(file_name, "object").strip() + "."

        w, h = img.size
        # resize the image
        r = 1.0
        if h > self.max_size or w > self.max_size:
            r = self.max_size / max(h, w)
        if r * h < self.min_size or w * r < self.min_size:
            r = self.min_size / min(h, w)
        nh, nw = int(r * h), int(r * w)
        img = img.resize((nw, nh), resample=Image.BICUBIC)

        density_map = np.load(density_path).astype(np.float32)
        pt_map = np.zeros((nh, nw), dtype=np.int32)
        points = (np.array(img_info["points"]) * r).astype(np.int32)
        boxes = np.array(img_info["box_examples_coordinates"]) * r
        boxes = boxes[: self.box_number, :, :]
        gtcount = points.shape[0]

        # crop patches and data transformation
        target = dict()
        patches = []
        scale_embedding = []

        # print('boxes:', boxes.shape[0])
        raw_points = points.copy()
        if points.shape[0] > 0:
            points[:, 0] = np.clip(points[:, 0], 0, nw - 1)
            points[:, 1] = np.clip(points[:, 1], 0, nh - 1)
            pt_map[points[:, 1], points[:, 0]] = 1
            for box in boxes:
                x1, y1 = box[0].astype(np.int32)
                x2, y2 = box[2].astype(np.int32)
                patch = img.crop((x1, y1, x2, y2))
                patches.append(self.query_transform(patch))
                # calculate scale
                scale = (x2 - x1) / nw * 0.5 + (y2 - y1) / nh * 0.5
                scale = scale // (0.5 / self.scale_number)
                scale = scale if scale < self.scale_number - 1 else self.scale_number - 1
                scale_embedding.append(scale)
        target["points"] = raw_points
        target["density_map"] = density_map * self.scaling
        target["pt_map"] = pt_map
        target["gtcount"] = gtcount
        target["scale_embedding"] = torch.tensor(scale_embedding)
        img, target = self.main_transform(img, target)
        patches = torch.stack(patches, dim=0)

        # 定义 Resize 操作，最短边放大为 800
        resize_transform = T.Resize(800)
        # 执行放大操作
        resized_img = resize_transform(img)
        resized_density_map = resize_transform(target["density_map"])
        if resized_density_map.sum() != 0:
            resized_density_map = (
                resized_density_map * torch.sum(target["density_map"]) / torch.sum(resized_density_map)
            )
        target["density_map"] = resized_density_map
        target["pt_map"] = resize_transform(target["pt_map"])
        ratio = resized_img.shape[1] / img.shape[1]
        target["points"] = target["points"] * ratio

        resized_boxes = boxes * ratio
        return resized_img, patches, target, torch.tensor(resized_boxes), target_class, file_name


class MainTransform(object):
    def __init__(self):
        self.img_trans = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )

    def __call__(self, img, target):
        img = self.img_trans(img)
        density_map = target["density_map"]
        pt_map = target["pt_map"]
        pt_map = torch.from_numpy(pt_map).unsqueeze(0)
        density_map = torch.from_numpy(density_map).unsqueeze(0)
        target["density_map"] = density_map.float()
        target["pt_map"] = pt_map.float()

        return img, target


def get_query_transforms(exemplar_size):
    return transforms.Compose(
        [
            transforms.Resize(exemplar_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
