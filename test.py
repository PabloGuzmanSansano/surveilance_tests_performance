import time
import torch

def test_model_time(model, data, frame_fun=None) -> tuple[float,float]:
    with torch.no_grad():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

        frame_times = []

        for frame, mask in data:
            if frame_fun:
                frame = frame_fun(frame)

            frame = frame.to(device).float()        
            mask = mask.to(device).float()
            
            frame_initial = time.time()
            pred = model(frame)
            frame_final = time.time()

            frame_times.append((frame_final - frame_initial))

        
        

        avg_frametime = sum(frame_times)/len(frame_times)
        avg_framerate = len(frame_times)/sum(frame_times)


        print(f"{model.__class__.__name__}: FrameTime: {avg_frametime}, FPS: {avg_framerate}")
        return (avg_frametime, avg_framerate)


def unsqueeze_frame(frame):
    return frame.unsqueeze(0)

from superfastmodnet.model import SuperFastMODNet
from proposed3dmodnet.model import SmallTemporalMODNet
from proposedavgmodnet.model import SiameseAvgDiffNet

from dataset import KFrameVideoDataset, SingleVideoDataset

paper_model = SuperFastMODNet()
temporal_model = SmallTemporalMODNet()
siamese_model =  SiameseAvgDiffNet()

paper_model.load_state_dict(torch.load("./models/paper_model.pth"))
temporal_model.load_state_dict(torch.load("./models/temporal_3d_model.pth"))
siamese_model.load_state_dict(torch.load("./models/avg_model.pth"))
siamese_model.clear_background()


k_data = KFrameVideoDataset("../DAVIS", "bear", k=3)
data = SingleVideoDataset("../DAVIS", "bear")



test_model_time(paper_model, data, frame_fun=unsqueeze_frame)
test_model_time(temporal_model,k_data, frame_fun=unsqueeze_frame)
test_model_time(siamese_model, data)

from torchvision.utils import save_image
from torchviz import make_dot

def get_example(model, data, frame_fun=None):
    frame, _ = data[0]

    frame = frame.float()
    if frame_fun: 
        frame = frame_fun(frame)

    pred = model(frame)

    

    dot = make_dot(pred, params=dict(model.named_parameters()))

    dot.format = "svg"
    save_image(pred,f"{model.__class__.__name__}.png")
    dot.render(f"{model.__class__.__name__}_svg")


get_example(paper_model, data, frame_fun=unsqueeze_frame)
get_example(temporal_model, k_data, frame_fun=unsqueeze_frame)
get_example(siamese_model, data)

_, mask = data[0]

mask = mask.float()

save_image(mask, "ground_truth.png")