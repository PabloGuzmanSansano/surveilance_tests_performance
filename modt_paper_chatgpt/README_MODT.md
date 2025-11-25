Based on 


MODT - Minimal implementation
----------------------------
Files created:
- /mnt/data/modt.py  : main pipeline script (run with Python 3)
- PAPER PDF referenced at /mnt/data/s00034-019-01234-7-2.pdf (uploaded by user, included as reference)

Requirements:
- Python 3.8+
- pip install torch torchvision numpy opencv-python

Example usage:
python /mnt/data/modt.py --video /path/to/your/video.mp4

Outputs:
- /mnt/data/modt_output.avi (visualized tracking video) if visualization not disabled

Notes:
- This is a practical, simplified reproduction of the paper pipeline (morphology + RG + Kalman + PGA).
- The PGA implementation is simplified (randomized shrinking search) — it's a proof-of-concept to tune Q/R/P0.
- Tweak thresholds and parameters for your dataset for better results.
