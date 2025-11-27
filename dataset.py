import torch
import os 
from torch.utils.data import Dataset
from torchvision.io import read_file, decode_image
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
            for line in file:
                i, m = line.strip().split()
                self.imgs.append(self.root + i)
                self.masks.append(self.root + m)
        self.transforms = transform or transforms.Resize(output_res, interpolation=transforms.InterpolationMode.NEAREST)

    def __getitem__(self, index):
        img_path = self.imgs[index]
        mask_path = self.masks[index]
        img = decode_image(img_path)
        mask = decode_image(mask_path)
        img = self.transforms(img)
        mask = self.transforms(mask)

        # Always keep one channel only
        if mask.dim() == 3:
            mask = mask[:1]      # force [1, H, W]
        else:
            mask = mask.unsqueeze(0)


        return img, mask


    def __len__(self):
        return len(self.imgs)



class SingleVideoDataset(Dataset):
    def __init__(self, DAVIS_root, video_folder ,input_res="480p", output_res=(240,320) ,img_set="train.txt",transform=None):
        super().__init__()
        self.root = DAVIS_root
        self.input_res = input_res
        self.folder = video_folder
        self.transforms = transform
        # load all image files, sorting them to
        # ensure that they are aligned
        self.imgs = list(sorted(os.listdir(os.path.join(self.root, "JPEGImages", input_res, video_folder))))
        self.masks = list(sorted(os.listdir(os.path.join(self.root, "Annotations", input_res, video_folder))))
        self.transforms = transform or transforms.Resize(output_res, interpolation=transforms.InterpolationMode.NEAREST)

    def __getitem__(self, index):
        img_path = os.path.join(self.root, "JPEGImages",self.input_res, self.folder ,self.imgs[index])
        mask_path = os.path.join(self.root, "Annotations",self.input_res, self.folder, self.masks[index])
        img = decode_image(img_path)
        mask = decode_image(mask_path)
        img = self.transforms(img)
        mask = self.transforms(mask)
        # Always keep one channel only
        if mask.dim() == 3:
            mask = mask[:1]      # force [1, H, W]
        else:
            mask = mask.unsqueeze(0)

        return img, mask


    def __len__(self):
        return len(self.imgs)
    
class KFrameVideoDataset(SingleVideoDataset):
    def __init__(self, DAVIS_root, video_folder, input_res="480p", output_res=(240, 320), img_set="train.txt", transform=None, k=3):
        super().__init__(DAVIS_root, video_folder, input_res, output_res, img_set, transform)
        self.k = k

        if k > len(self.imgs) or k < 1:
            return None

    def __getitem__(self, index):
        imgs = []
        for i in range(index,index+self.k):
            img_path = os.path.join(self.root, "JPEGImages",self.input_res, self.folder ,self.imgs[index])
            img = decode_image(img_path)
            imgs.append(img)
        mask_path = os.path.join(self.root, "Annotations",self.input_res, self.folder, self.masks[index])
        mask = decode_image(mask_path)
        img = self.transforms(img)
        mask = self.transforms(mask)
        # Always keep one channel only
        if mask.dim() == 3:
            mask = mask[:1]      # force [1, H, W]
        else:
            mask = mask.unsqueeze(0)

        imgs = torch.cat(imgs, dim=1)

        return imgs, mask

    def __len__(self):
        return (super().__len__())-(self.k-1)