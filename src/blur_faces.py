"""Run from the project root. Manual face selection, local preview and explicit save."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path.cwd()
if Path(__file__).parent.name == 'src':
    ROOT = Path(__file__).resolve().parents[1]
FILES = ['kmeans_gallery.png', 'v0.2/kmeans5_gallery.png', 'v0.3/patch_comparison.png']

def blur(image, boxes, scale):
    out = image.copy()
    for box in boxes:
        x,y,w,h = [round(float(v)/scale) for v in box]
        region = out[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
        region[:] = cv2.GaussianBlur(region,(0,0),max(w,h)*0.45)
    return out

def main():
    folder = ROOT/'assets/figures'
    for file in FILES:
        path = ROOT/'outputs'/file
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f'Cannot read {path}. Run from the project root.')
        h,w = image.shape[:2]
        scale = min(1,1120/w,660/h)
        def preview(im):
            return cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        while True:
            print(path.name, 'Drag, Enter per face, Esc to preview.',flush=True)
            title = 'Select faces - Enter per face - Esc to preview'
            boxes = cv2.selectROIs(title,preview(image),showCrosshair=True,fromCenter=False)
            cv2.destroyAllWindows()
            result = blur(image,boxes,scale)
            title = f'{len(boxes)} selected - S save - R redo - N skip - Q quit'
            cv2.imshow(title,preview(result))
            while True:
                key = cv2.waitKey(50) & 255
                if key in b'sSrRnNqQ' or key==27: break
                if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    key=27
                    break
            cv2.destroyAllWindows()
            if key in b'qQ' or key==27: return
            if key in b'rR': continue
            if key in b'sS' and len(boxes):
                folder.mkdir(parents=True,exist_ok=True)
                dest=folder/path.name
                if not cv2.imwrite(str(dest),result): raise IOError(dest)
                print('Saved',dest)
            else:
                print('Unchanged; review before publishing:',path.name)
            break

if __name__=='__main__':
    try: main()
    finally: cv2.destroyAllWindows()
