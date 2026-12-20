import sys
from pathlib import Path
import cv2
from PIL import Image,ImageDraw
root=Path(__file__).parent
out=root/'figures';out.mkdir(exist_ok=True)
for arg in sys.argv[1:]:
    folder=Path(arg)
    cap=cv2.VideoCapture(str(folder/'video.mp4'))
    canvas=Image.new('RGB',(336*6,216*4),'white');draw=ImageDraw.Draw(canvas)
    index=0;seen=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if index%8==0:
            r,c=divmod(seen,6)
            image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).resize((336,192))
            canvas.paste(image,(c*336,r*216+24))
            draw.text((c*336+4,r*216+4),f'{folder.name} f{index:03d}',fill='black')
            seen+=1
        index+=1
    cap.release();assert index==192,index
    canvas.save(out/f'{folder.name}_contact.jpg',quality=95)
    print(out/f'{folder.name}_contact.jpg')
