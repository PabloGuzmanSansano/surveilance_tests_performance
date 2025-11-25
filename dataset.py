import torch
import os 
from torch.utils.data import Dataset
from torchvision.io import decode_image
import torchvision.transforms as transforms


# Para entrenamiento donde 
class VariableVideoDataset(Dataset):
    def __init__(self, DAVIS_root,input_res="480p", output_res=(240,320) ,img_set="train.txt",transform=None):
        super().__init__()
        self.output_res = output_res
        self.root = DAVIS_root
        with open(os.path.join(self.root, "ImageSets", input_res, img_set)) as file:
            self.imgs = []
            self.masks = []
            for i, m in [line.strip().split(" ") for line in file]:
                self.imgs.append(self.root + "/"+ i)
                self.masks.append(self.root + "/" + m)
        self.transforms = transform or transforms.Resize(output_res, interpolation=transforms.InterpolationMode.NEAREST)

    def __getitem__(self, index):
        img_path = self.imgs[index]
        mask_path = self.masks[index]
        img = decode_image(img_path)
        mask = decode_image(mask_path)
        img = self.transforms(img)
        mask = self.transforms(mask)
        return img, mask


    def __len__(self):
        return len(self.imgs)



