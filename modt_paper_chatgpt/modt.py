#!/usr/bin/env python3
"""
MODT - Minimal reproducible implementation inspired by:
\"Multi-object Detection and Tracking (MODT) Machine Learning Model for Real-Time Video Surveillance Systems\"
(M. Elhoseny, Circuits, Systems, and Signal Processing, 2020)

This script implements the full pipeline in a practical form:
- Video -> frames
- Gaussian denoising
- Background subtraction (running average / frame difference)
- Morphological ops (open/close, dilation/erosion)
- Region growing segmentation (block-seeded simple implementation)
- Kalman filter for each tracked object (PyTorch implementation)
- Simple PGA-like optimizer to tune Kalman noise matrices on a small validation set
- Similarity matching (Minkowski distance) to associate detections to tracks

This is an educational implementation — parameters and optimizers are simplified but match the paper's modules.
"""

import argparse
import os
import cv2
import numpy as np
import torch
from collections import deque, defaultdict
import math
import time

# Path to the uploaded paper (kept here per user's uploaded file)
PAPER_PDF = "/mnt/data/s00034-019-01234-7-2.pdf"

# -------------------- Utilities --------------------
def gaussian_blur(frame, ksize=(5,5), sigma=1.0):
    return cv2.GaussianBlur(frame, ksize, sigma)

def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Background subtractor using running average (simple & effective)
class RunningBackground:
    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.bg = None
    def apply(self, frame_gray):
        if self.bg is None:
            self.bg = frame_gray.astype(np.float32)
            return np.zeros_like(frame_gray)
        cv2.accumulateWeighted(frame_gray.astype(np.float32), self.bg, self.alpha)
        fg = cv2.absdiff(frame_gray, cv2.convertScaleAbs(self.bg))
        return fg

# Morphology & thresholding pipeline
def morph_and_threshold(fg_mask, thresh=30, kernel_size=5):
    _, th = cv2.threshold(fg_mask, thresh, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    # closing to fill holes, opening to remove noise
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened

# Simple seeded region growing on connected components: for each connected component, grow to nearby similar pixels
def region_growing(binary_mask, frame_gray, intensity_tol=15, max_pixels=20000):
    # Find contours in binary mask -> use as seeds
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    h, w = binary_mask.shape
    visited = np.zeros_like(binary_mask, dtype=bool)
    for cnt in contours:
        x,y,wc,hc = cv2.boundingRect(cnt)
        cx = x + wc//2
        cy = y + hc//2
        seed_val = frame_gray[cy, cx]
        stack = [(cy, cx)]
        region_coords = []
        while stack and len(region_coords) < max_pixels:
            py, px = stack.pop()
            if py < 0 or px < 0 or py >= h or px >= w: 
                continue
            if visited[py, px]: 
                continue
            visited[py, px] = True
            if abs(int(frame_gray[py, px]) - int(seed_val)) <= intensity_tol and binary_mask[py, px] > 0:
                region_coords.append((px, py))
                # 4-neighbourhood
                stack.append((py+1, px))
                stack.append((py-1, px))
                stack.append((py, px+1))
                stack.append((py, px-1))
        if len(region_coords) >= 25:  # ignore tiny regions
            xs = [p[0] for p in region_coords]
            ys = [p[1] for p in region_coords]
            minx, maxx = min(xs), max(xs)
            miny, maxy = min(ys), max(ys)
            regions.append({'bbox':(minx, miny, maxx-minx, maxy-miny), 'centroid':(int(np.mean(xs)), int(np.mean(ys))), 'area':len(region_coords)})
    return regions

# Minkowski similarity used in paper: implement as similarity score (lower => more similar)
def minkowski_similarity(a, b, d=2):
    # a and b are vectors like [x, y, w, h]
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    denom = np.maximum(np.abs(a - b).max(), 1e-6)
    return (np.sum(np.abs(a - b) / denom))**(1.0/d)

# -------------------- Kalman Filter (PyTorch) --------------------
class KalmanFilterTorch:
    def __init__(self, dt=1.0, process_var=1.0, meas_var=10.0):
        # state: [cx, cy, vx, vy, w, h, vw, vh] - position, velocity, size and size velocity
        self.device = torch.device('cpu')
        self.dt = dt
        self.dim_x = 8
        self.dim_z = 4  # we'll measure cx, cy, w, h
        # Transition matrix (constant velocity model for position & size)
        F = torch.eye(self.dim_x)
        F[0,2] = dt
        F[1,3] = dt
        F[4,6] = dt
        F[5,7] = dt
        self.F = F.to(self.device)
        # Measurement matrix
        H = torch.zeros((self.dim_z, self.dim_x))
        H[0,0] = 1.0
        H[1,1] = 1.0
        H[2,4] = 1.0
        H[3,5] = 1.0
        self.H = H.to(self.device)
        # Covariances (will be tuned)
        self.Q = torch.eye(self.dim_x) * process_var
        self.R = torch.eye(self.dim_z) * meas_var
        self.P = torch.eye(self.dim_x) * 500.0  # large initial uncertainty
        # current state
        self.x = torch.zeros((self.dim_x,1))
    def initiate(self, cx, cy, w, h):
        with torch.no_grad():
            x = torch.zeros((self.dim_x,1))
            x[0,0] = float(cx)
            x[1,0] = float(cy)
            x[4,0] = float(w)
            x[5,0] = float(h)
            self.x = x
            self.P = torch.eye(self.dim_x) * 100.0
    def predict(self):
        with torch.no_grad():
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.t() + self.Q
    def update(self, z):
        # z: [cx, cy, w, h] as numpy array or torch tensor (dim_z,)
        z = torch.tensor(z, dtype=torch.float32).view(self.dim_z,1)
        with torch.no_grad():
            S = self.H @ self.P @ self.H.t() + self.R
            K = self.P @ self.H.t() @ torch.inverse(S)
            y = z - (self.H @ self.x)
            self.x = self.x + K @ y
            I = torch.eye(self.dim_x)
            self.P = (I - K @ self.H) @ self.P
    def get_state(self):
        arr = self.x.detach().cpu().numpy().reshape(-1)
        # return cx, cy, w, h plus velocities if needed
        return {'cx':arr[0], 'cy':arr[1], 'w':arr[4], 'h':arr[5]}

# -------------------- Simple Probability-based Grasshopper Algorithm (PGA) - simplified --------------------
def simple_pga_optimize(kf_template, val_frames, val_detections, n_iter=20, pop=10):
    """
    Simplified PGA: random search with decreasing step (simulates pr shrink)
    - kf_template: an instance of KalmanFilterTorch used to clone base matrices
    - val_frames, val_detections: small sample of frames and detections to evaluate fitness
    Returns selected process_var, meas_var, P_scale
    """
    # initial hyperparams
    best = None
    # search ranges
    p_range = [0.01, 50.0]
    r_range = [1.0, 200.0]
    P0_range = [1.0, 1000.0]
    # initialize population randomly
    rng = np.random.RandomState(42)
    candidates = []
    for _ in range(pop):
        p = float(10**rng.uniform(np.log10(p_range[0]), np.log10(p_range[1])))
        r = float(10**rng.uniform(np.log10(r_range[0]), np.log10(r_range[1])))
        P0 = float(10**rng.uniform(np.log10(P0_range[0]), np.log10(P0_range[1])))
        candidates.append((p,r,P0))
    def fitness(params):
        p,r,P0 = params
        # evaluate on val set: initialize KF with these params and measure mean centroid error across available detections
        kf = KalmanFilterTorch(dt=kf_template.dt, process_var=p, meas_var=r)
        total_err = 0.0
        count = 0
        for frame_dets in val_detections:
            # naive: for each det, update KF and compute residual
            for det in frame_dets:
                cx,cy,w,h = det['centroid'][0], det['centroid'][1], det['bbox'][2], det['bbox'][3]
                # init if not initialized
                if count == 0:
                    kf.initiate(cx,cy,w,h)
                    count += 1
                    continue
                kf.predict()
                pred = kf.get_state()
                # use measured z to update
                z = [cx, cy, w, h]
                kf.update(z)
                post = kf.get_state()
                err = math.hypot(pred['cx']-cx, pred['cy']-cy)
                total_err += err
                count += 1
        if count==0:
            return float('inf')
        return total_err / count
    # iterative shrink (very simplified)
    for it in range(n_iter):
        scores = [(fitness(c), c) for c in candidates]
        scores.sort(key=lambda x: x[0])
        best_score, best_params = scores[0]
        # shrink candidates around best
        new_candidates = [best_params]
        for _ in range(pop-1):
            p,r,P0 = best_params
            # jitter multiplicatively with shrinking magnitude
            scale = 0.7 ** (it+1)
            p_new = max(1e-6, p * (1 + rng.uniform(-scale, scale)))
            r_new = max(1e-6, r * (1 + rng.uniform(-scale, scale)))
            P0_new = max(1e-6, P0 * (1 + rng.uniform(-scale, scale)))
            new_candidates.append((p_new, r_new, P0_new))
        candidates = new_candidates
    return best_params

# -------------------- Tracking manager --------------------
class Track:
    def __init__(self, track_id, det, kf_params=None):
        self.id = track_id
        cx, cy = det['centroid']
        w,h = det['bbox'][2], det['bbox'][3]
        self.kf = KalmanFilterTorch(process_var=1.0, meas_var=10.0)
        self.kf.initiate(cx,cy,w,h)
        self.bbox = det['bbox']
        self.centroid = det['centroid']
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.trace = deque(maxlen=30)
    def predict(self):
        self.kf.predict()
        s = self.kf.get_state()
        self.centroid = (s['cx'], s['cy'])
        self.bbox = (int(s['cx']-s['w']/2), int(s['cy']-s['h']/2), int(s['w']), int(s['h']))
        self.age += 1
        self.time_since_update += 1
        return self.centroid
    def update(self, det):
        cx,cy = det['centroid']
        w,h = det['bbox'][2], det['bbox'][3]
        self.kf.update([cx,cy,w,h])
        s = self.kf.get_state()
        self.centroid = (s['cx'], s['cy'])
        self.bbox = (int(s['cx']-s['w']/2), int(s['cy']-s['h']/2), int(s['w']), int(s['h']))
        self.hits += 1
        self.time_since_update = 0

class TrackerManager:
    def __init__(self, max_age=30, iou_threshold=0.5):
        self.tracks = []
        self.next_id = 1
        self.max_age = max_age
    def step(self, detections):
        # Predict step
        for tr in self.tracks:
            tr.predict()
        # Associate by centroid similarity (Minkowski)
        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_dets = list(range(len(detections)))
        matches = []
        if len(self.tracks) > 0 and len(detections) > 0:
            cost = np.zeros((len(self.tracks), len(detections)), dtype=float)
            for i, tr in enumerate(self.tracks):
                for j, det in enumerate(detections):
                    a = [tr.centroid[0], tr.centroid[1], tr.bbox[2], tr.bbox[3]]
                    b = [det['centroid'][0], det['centroid'][1], det['bbox'][2], det['bbox'][3]]
                    cost[i,j] = minkowski_similarity(a,b)
            # greedy matching
            while True:
                idx = np.unravel_index(np.argmin(cost), cost.shape)
                i,j = idx
                if cost[i,j] > 2.0:  # threshold for accepting a match (tunable)
                    break
                matches.append((i,j))
                cost[i,:] = 1e6
                cost[:,j] = 1e6
                unmatched_tracks.remove(i)
                unmatched_dets.remove(j)
                if cost.min() > 1e5:
                    break
        # update matches
        for i,j in matches:
            self.tracks[i].update(detections[j])
        # create new tracks for unmatched detections
        for j in unmatched_dets:
            self.tracks.append(Track(self.next_id, detections[j]))
            self.next_id += 1
        # remove dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        # collect results
        results = []
        for tr in self.tracks:
            results.append({'id': tr.id, 'bbox': tr.bbox, 'centroid': (int(tr.centroid[0]), int(tr.centroid[1])), 'hits': tr.hits})
        return results

# -------------------- Main processing --------------------
def process_video(video_path, visualize=True, sample_for_pga=50):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    bg = RunningBackground(alpha=0.02)
    tracker = TrackerManager(max_age=30)
    out_frames = []
    frame_idx = 0
    val_sample_detections = []
    start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        frame_small = cv2.resize(frame, (640,360))
        blur = gaussian_blur(frame_small, ksize=(5,5), sigma=1.0)
        gray = to_gray(blur)
        fg = bg.apply(gray)
        morph = morph_and_threshold(fg, thresh=25, kernel_size=5)
        regions = region_growing(morph, gray, intensity_tol=20)
        # convert regions to detections expected format
        detections = []
        for r in regions:
            detections.append({'bbox':r['bbox'], 'centroid':r['centroid'], 'area':r['area']})
        # store small sample for PGA validation
        if frame_idx <= sample_for_pga:
            val_sample_detections.append(detections)
        # tracking step
        res = tracker.step(detections)
        # visualization
        if visualize:
            vis = frame_small.copy()
            for d in detections:
                x,y,wc,hc = d['bbox']
                cv2.rectangle(vis, (x,y), (x+wc, y+hc), (0,255,0), 1)
                cv2.circle(vis, (d['centroid'][0], d['centroid'][1]), 2, (0,255,0), -1)
            for r in res:
                x,y,wc,hc = r['bbox']
                cv2.rectangle(vis, (x,y), (x+wc, y+hc), (255,0,0), 2)
                cv2.putText(vis, f"ID:{r['id']}", (x, max(y-6,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,0,0), 1)
            out_frames.append(vis)
        # for brevity, limit runtime on example
        if frame_idx > 500:
            break
    cap.release()
    duration = time.time() - start
    print(f"Processed {frame_idx} frames in {duration:.1f}s, average {frame_idx/duration:.2f} FPS (approx).")
    # Optionally run a simple PGA optimization on collected sample (very small example)
    try:
        if len(val_sample_detections) > 2:
            print("Running simplified PGA optimization on sample... (this may take a short while)")
            kf_template = KalmanFilterTorch()
            best_p, best_r, best_P0 = simple_pga_optimize(kf_template, None, val_sample_detections, n_iter=6, pop=6)
            print("PGA best params (process_var, meas_var, P0):", best_p, best_r, best_P0)
    except Exception as e:
        print("PGA optimization failed (non-fatal):", e)
    # write a small video of output (if visualization enabled)
    if visualize and out_frames:
        h,w,_ = out_frames[0].shape
        out_path = "/mnt/data/modt_output.avi"
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(out_path, fourcc, 20.0, (w,h))
        for f in out_frames:
            writer.write(f)
        writer.release()
        print("Output video written to:", out_path)
    return out_frames

# -------------------- CLI --------------------
def main():
    parser = argparse.ArgumentParser(description="Minimal MODT pipeline (PyTorch + OpenCV)")
    parser.add_argument('--video', required=True, help='Path to input video')
    parser.add_argument('--no-vis', action='store_true', help='Disable visualization and saving video')
    args = parser.parse_args()
    frames = process_video(args.video, visualize=not args.no_vis)
    print("Done. Paper used for reference:", PAPER_PDF)

if __name__ == '__main__':
    main()
