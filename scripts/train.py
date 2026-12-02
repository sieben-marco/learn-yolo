from ultralytics import YOLO

def main():
  model = YOLO("yolo11s-seg.pt")

  model.train(
    data="datasets/postes/data.yaml",
    epochs=80,
    imgsz=640,
    batch=8,
    nbs=8,
    amp=False,
    device="mps",
    workers=0,
    patience=40,
    name="postes_v3",
  )

if __name__ == "__main__":
  main()
