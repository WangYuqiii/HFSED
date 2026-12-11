import os
import json
import torch
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class SAR_Dataset(Dataset):
    def __init__(self, root, mode='train'):
        self.root = root
        self.img_dir = os.path.join(root, "JPEGImages")
        self.ann_dir = os.path.join(root, "Annotations")
        self.img_names = sorted(os.listdir(self.img_dir))

        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.img_names)

    def _parse_annotation(self, img_name):
        base_name = os.path.splitext(img_name)[0]
        ann_path = os.path.join(self.ann_dir, base_name + '.xml')
        if not os.path.exists(ann_path):
            return []
        tree = ET.parse(ann_path)
        xml_root = tree.getroot()
        boxes = []
        for obj in xml_root.findall('object'):
            name_el = obj.find('name')
            if name_el is None:
                continue
            if name_el.text not in ('Vehicle', 'ship', 'boat', 'car', 'airplane', 'tank'):
                continue
            rbndbox = obj.find('rbndbox')
            if rbndbox is None:
                continue
            cx = float(rbndbox.find('cx').text)
            cy = float(rbndbox.find('cy').text)
            w = float(rbndbox.find('w').text)
            h = float(rbndbox.find('h').text)
            angle = float(rbndbox.find('angle').text)
            boxes.append((cx, cy, w, h, angle))
        return boxes

    def _create_ship_mask(self, bboxes, size=512):
        mask = np.zeros((size, size), dtype=np.float32)
        for cx, cy, w, h, angle in bboxes:
            rect = ((cx, cy), (w, h), angle)
            box = cv2.boxPoints(rect)
            box = np.int32(box)
            cv2.fillPoly(mask, [box], 1.0)
        return torch.from_numpy(mask).unsqueeze(0)  # [1, H, W]

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        boxes = self._parse_annotation(img_name)
        ship_mask = self._create_ship_mask(boxes)
        return image, ship_mask


class SARAircraftDataset(Dataset):
    """
    SAR-AIRcraft-1.0 dataset adapter.

    It keeps the same return format as SAR_Dataset: image tensor and a
    single-channel target mask at 512x512. The original dataset uses
    Pascal VOC axis-aligned bndbox annotations on 800x800 SAR images.
    """

    def __init__(self, root, mode="train", include_other=True, return_scatter=False):
        self.root = root
        self.mode = mode
        self.include_other = include_other
        self.return_scatter = return_scatter
        self.img_dir = os.path.join(root, "JPEGImages")
        self.ann_dir = os.path.join(root, "Annotations")
        self.split_dir = os.path.join(root, "ImageSets", "Main")

        split_name = "val" if mode == "valid" else mode
        split_path = os.path.join(self.split_dir, f"{split_name}.txt")
        if os.path.exists(split_path):
            with open(split_path, "r", encoding="utf-8") as f:
                names = [line.strip() for line in f if line.strip()]
            self.img_names = [name if name.lower().endswith(".jpg") else f"{name}.jpg" for name in names]
        else:
            self.img_names = sorted(x for x in os.listdir(self.img_dir) if x.lower().endswith(".jpg"))

        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.img_names)

    def _parse_annotation(self, img_name):
        base_name = os.path.splitext(img_name)[0]
        ann_path = os.path.join(self.ann_dir, base_name + ".xml")
        if not os.path.exists(ann_path):
            return [], (800, 800)

        tree = ET.parse(ann_path)
        xml_root = tree.getroot()
        size_el = xml_root.find("size")
        if size_el is not None:
            src_w = float(size_el.findtext("width", "800"))
            src_h = float(size_el.findtext("height", "800"))
        else:
            src_w, src_h = 800.0, 800.0

        boxes = []
        for obj in xml_root.findall("object"):
            name = obj.findtext("name", "").strip()
            if name == "other" and not self.include_other:
                continue
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(bndbox.findtext("xmin", "0"))
            ymin = float(bndbox.findtext("ymin", "0"))
            xmax = float(bndbox.findtext("xmax", "0"))
            ymax = float(bndbox.findtext("ymax", "0"))
            boxes.append((xmin, ymin, xmax, ymax))
        return boxes, (src_w, src_h)

    def _create_target_mask(self, boxes, src_size, dst_size=512):
        src_w, src_h = src_size
        sx = dst_size / max(src_w, 1.0)
        sy = dst_size / max(src_h, 1.0)
        mask = np.zeros((dst_size, dst_size), dtype=np.float32)
        for xmin, ymin, xmax, ymax in boxes:
            x1 = int(np.floor(xmin * sx))
            y1 = int(np.floor(ymin * sy))
            x2 = int(np.ceil(xmax * sx))
            y2 = int(np.ceil(ymax * sy))
            x1 = max(0, min(dst_size - 1, x1))
            y1 = max(0, min(dst_size - 1, y1))
            x2 = max(0, min(dst_size, x2))
            y2 = max(0, min(dst_size, y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1.0
        return torch.from_numpy(mask).unsqueeze(0)

    def _create_scatter_mask(self, image, bbox_mask):
        gray = image.mean(dim=0, keepdim=True)
        target = bbox_mask.float().clamp(0.0, 1.0)
        if target.sum() < 1.0:
            return target

        dx = torch.nn.functional.pad(gray[:, :, 1:] - gray[:, :, :-1], (0, 1, 0, 0))
        dy = torch.nn.functional.pad(gray[:, 1:, :] - gray[:, :-1, :], (0, 0, 0, 1))
        grad = torch.sqrt(dx * dx + dy * dy + 1e-6)

        denom = target.sum() + 1e-6
        mu_i = (gray * target).sum() / denom
        std_i = torch.sqrt((((gray - mu_i) ** 2) * target).sum() / denom + 1e-6)
        mu_g = (grad * target).sum() / denom
        std_g = torch.sqrt((((grad - mu_g) ** 2) * target).sum() / denom + 1e-6)

        bright = gray > (mu_i + 0.35 * std_i)
        edge = grad > (mu_g + 0.35 * std_g)
        scatter = target * (bright | edge).float()
        if scatter.sum() < 16:
            scatter = target * bright.float()
        if scatter.sum() < 16:
            scatter = target
        return scatter.clamp(0.0, 1.0)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        boxes, src_size = self._parse_annotation(img_name)
        target_mask = self._create_target_mask(boxes, src_size)
        if self.return_scatter:
            scatter_mask = self._create_scatter_mask(image, target_mask)
            return image, target_mask, scatter_mask
        return image, target_mask


class SARBoxDataset(SARAircraftDataset):
    """Generic Pascal VOC bndbox SAR dataset adapter."""


class MTSAREnhanceDataset(Dataset):
    """
    Unified MT-SAR-Enhance COCO bbox dataset adapter.

    Return format matches the existing enhancement training scripts:
        image: [3, 512, 512], in [0, 1]
        target_mask: [1, 512, 512], binary

    The target mask is generated from COCO segmentation when available and
    falls back to axis-aligned bbox otherwise.
    """

    def __init__(self, root="data/MT-SAR-Enhance", split="train", sources=None):
        self.root = root
        self.split = "val" if split in ("valid", "validation") else split
        ann_path = os.path.join(root, "annotations", f"instances_{self.split}.json")
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"MT-SAR annotation not found: {ann_path}")
        with open(ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        source_set = set(sources) if sources else None
        images = coco.get("images", [])
        if source_set is not None:
            images = [img for img in images if img.get("source_dataset") in source_set]
        self.images = sorted(images, key=lambda x: x["id"])
        self.image_ids = {img["id"] for img in self.images}

        self.anns_by_image = {img["id"]: [] for img in self.images}
        for ann in coco.get("annotations", []):
            if ann.get("image_id") in self.image_ids:
                self.anns_by_image[ann["image_id"]].append(ann)

        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.images)

    def _create_target_mask(self, img_info, anns, dst_size=512):
        src_w = float(img_info["width"])
        src_h = float(img_info["height"])
        sx = dst_size / max(src_w, 1.0)
        sy = dst_size / max(src_h, 1.0)
        mask = np.zeros((dst_size, dst_size), dtype=np.float32)

        for ann in anns:
            used_seg = False
            for poly in ann.get("segmentation") or []:
                if not isinstance(poly, list) or len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                pts[:, 0] = np.clip(pts[:, 0], 0, dst_size - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, dst_size - 1)
                cv2.fillPoly(mask, [pts.astype(np.int32)], 1.0)
                used_seg = True
            if used_seg:
                continue

            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = int(np.floor(x * sx))
            y1 = int(np.floor(y * sy))
            x2 = int(np.ceil((x + w) * sx))
            y2 = int(np.ceil((y + h) * sy))
            x1 = max(0, min(dst_size - 1, x1))
            y1 = max(0, min(dst_size - 1, y1))
            x2 = max(0, min(dst_size, x2))
            y2 = max(0, min(dst_size, y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 1.0

        return torch.from_numpy(mask).unsqueeze(0)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.root, img_info["file_name"])
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        mask = self._create_target_mask(img_info, self.anns_by_image[img_info["id"]])
        return image, mask
