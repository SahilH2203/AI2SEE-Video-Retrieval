from pathlib import Path
import av
import numpy as np
import json
from PIL import Image, ImageDraw

root = Path("demo/videos")
root.mkdir(exist_ok=True,parents=True)
for name, color, shape in [("ruby","red","ellipse"),("ocean","blue","rectangle")]:
    with av.open(str(root / (name+".mp4")), "w") as video:
        stream = video.add_stream("mpeg4",rate=12)
        stream.width, stream.height, stream.pix_fmt = 320,240,"yuv420p"
        for i in range(24):
            im = Image.new("RGB",(320,240),"white")
            getattr(ImageDraw.Draw(im),shape)((60+i,35,230+i,205),fill=color)
            frame = av.VideoFrame.from_ndarray(np.array(im),format="rgb24")
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
Path("demo/questions.json").write_text(json.dumps([
    {"id":"a","text":"a red circle on a white background"},
    {"id":"b","text":"a blue square on a white background"}]))
