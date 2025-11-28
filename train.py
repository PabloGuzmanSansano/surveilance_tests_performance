import torch
from torch import nn
from torch.utils.data import DataLoader
import os
import time


SAVE_PATH = "./models"


def train_video_mask_model(model, datasets, epochs: int, save_name=None):
    start_time = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    criterion = nn.BCELoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4)

    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for dataset in datasets:
            video_start_time = time.time()
            for frame, mask in dataset:
                frame_start_time = time.time()
                frame = frame.to(device).float()        
                mask = mask.to(device).float()

                mask = (mask > 0).float()


                optimizer.zero_grad()

                pred = model(frame)
                loss  = criterion(pred, mask)


                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

                elapsed_time = time.time()
                #print(f"elapsed time by frame: {(elapsed_time-frame_start_time):.3f}")

            model.clear_background()
            print(f"elapsed time by video: {(elapsed_time-video_start_time):.3f}")



        avg_loss = epoch_loss / sum(map(len, datasets))

        print(f"Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            if save_name:
                torch.save(model.state_dict(),os.path.join(SAVE_PATH, save_name))
            print("model saved")


    end_time = time.time()

    print(f"train time: {(end_time - start_time):.3f}")


    return model


def train_k_image_mask_model(model,datasets, epochs: int, save_name=None):
    start_time = time.time()
    def _get_dataloader(x):
        if isinstance(x, DataLoader):
            return x
        return DataLoader(x, batch_size=8, shuffle=True, num_workers=4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    criterion = nn.BCELoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4)

    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for dataset in datasets:

            dataloader = _get_dataloader(dataset)
            for frames, masks in dataloader:
                frames = frames.to(device).float()        
                masks = masks.to(device).float()

                masks = (masks > 0).float()


                optimizer.zero_grad()

                preds = model(frames)
                loss  = criterion(preds, masks)


                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

                elapsed_time = time.time()
                print(f"elapsed time by batch: {(elapsed_time-start_time):.3f}")

            avg_loss = epoch_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            if save_name:
                torch.save(model.state_dict(),os.path.join(SAVE_PATH, save_name))
            print("model saved")


    end_time = time.time()

    print(f"train time: {(end_time - start_time):.3f}")


    return model




def train_image_mask_model(model,dataset, epochs: int, save_name=None):
    start_time = time.time()
    def _get_dataloader(x):
        if isinstance(x, DataLoader):
            return x
        return DataLoader(x, batch_size=8, shuffle=True, num_workers=4)

    dataloader = _get_dataloader(dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    criterion = nn.BCELoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-4)

    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for frames, masks in dataloader:
            frames = frames.to(device).float()        
            masks = masks.to(device).float()

            masks = (masks > 0).float()


            optimizer.zero_grad()

            preds = model(frames)
            loss  = criterion(preds, masks)


            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            elapsed_time = time.time()
            print(f"elapsed time by batch: {(elapsed_time-start_time):.3f}")

        avg_loss = epoch_loss / len(dataloader)

        print(f"Epoch [{epoch+1}/{epochs}]  Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            if save_name:
                torch.save(model.state_dict(),os.path.join(SAVE_PATH, save_name))
            print("model saved")


    end_time = time.time()

    print(f"train time: {(end_time - start_time):.3f}")


    return model



from dataset import KFrameVideoDataset, SingleVideoDataset, VariableVideoDataset
from proposed3dmodnet.model import SmallTemporalMODNet
from proposedavgmodnet.model import SiameseAvgDiffNet

datas = [SingleVideoDataset("../DAVIS", d) for d in os.listdir("../DAVIS/JPEGImages/480p/")]
model = SiameseAvgDiffNet()


model = train_video_mask_model(model, datas, 3, "avg_model.pth")



