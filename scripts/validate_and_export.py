from ultralytics import YOLO

def main():
  model = YOLO("runs/segment/postes_v3/weights/best.pt")

  print("=== 1. Validando best.pt ===")
  metrics = model.val(
    data="datasets/postes/data.yaml",
    imgsz=640,
    device="mps",
    workers=0,
    name="val_postes_v3",
    exist_ok=True,
  )

  print(f"Box mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
  print(f"Mask mAP50: {metrics.seg.map50:.4f} | mAP50-95: {metrics.seg.map:.4f}")

  print("\n=== 2. Exportando para ONNX ===")
  onnx_path = model.export(format="onnx", imgsz=640)
  print(f"ONNX salva em: {onnx_path}")

  print("\n=== 3. Exportando para CoreML ===")
  coreml_path = model.export(format="coreml", imgsz=640)
  print(f"CoreML salvo em: {coreml_path}")

if __name__ == "__main__":
  main()
