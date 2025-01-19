from ultralytics import YOLO
import torch
from ultralytics.yolo.utils.ops import xyxy2xywh
from ultralytics.yolo.utils.torch_utils import select_device, time_sync
from ultralytics.yolo.utils.plotting import Annotator, colors
import cv2

#We will using book for a demonstartion here.
model = YOLO(r'C:\Users\khow5\Master of FOE\Program\KSB DATASET training\runs_old\detect\BiFPN_EMA_WIOU_COCO_REAL\weights\best.pt')
device = select_device('0')
f = 185 #focal length
H_1 = 150 #Object Size
names = model.module.names if hasattr(model, 'module') else model.names
pred_classes = [43]  #classes called

def stream(source=0):
    global f, D
    if str(source).rsplit('.')[0] == 'jpg' or 'jpeg' or 'png':

        image = cv2.imread(source)
        resize_width = int(image.shape[1] * 20/ 100)
        resize_height = int(image.shape[0] * 20/ 100)
        dim = (resize_width, resize_height)
        frame = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
        results = model(frame, augment=True)
        # proccess
        annotator = Annotator(frame, line_width=2, pil=not ascii)
        det = results[0].boxes.data

        if det is not None and len(det):
            # filtering the classes you selected above
            for j in det:
                if int(j[5]) not in pred_classes:
                    det = det[det.eq(j).all(dim=1).logical_not()]
            # #Rescale boxes from img_size to im0 size

            for *xyxy, conf, cls in reversed(det):
                x2, y2, width, height = (xyxy2xywh(torch.tensor(xyxy).view(1, 4))).view(-1).tolist()
                bbox = (width + height) / 2

                c = int(cls)
                if c == 14:
                    D = ((f * H_1) / bbox)/100
                label = f'{names[c]} distance : {D:.2f}M'
                annotator.box_label(xyxy, label, color=colors(c, True))

        im0 = annotator.result()
        cv2.imshow('result', im0)
        cv2.waitKey(0)
        cv2.imwrite('result.png',im0)

if __name__ == '__main__':
    stream(r'C:\Users\khow5\Master of FOE\Program\TEST.jpg')



