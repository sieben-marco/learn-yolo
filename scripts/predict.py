from pathlib import Path
import cv2
from ultralytics import YOLO

def main():
  model = YOLO("runs/segment/postes_v3/weights/best.pt")
  output_dir = Path("outputs")
  output_dir.mkdir(exist_ok=True)

  results = model.predict(
    source="datasets/postes/images/val",
    imgsz=640,
    conf=0.5,
    iou=0.45,
    retina_masks=True,
    device="mps",
  )

  for r in results:
    img_name = Path(r.path).name
    h_orig, w_orig = r.orig_shape
    print(f"\n=== Imagem: {img_name} ({w_orig}x{h_orig})")

    if r.masks is None:
      print("  Nenhum poste detectado acima do conf=0.5.")
    else:
      masks_data = r.masks.data # Tensor (N, H, W) com 0 e 1
      masks_xy = r.masks.xy     # Polígonos em pixels reais
      masks_xyn = r.masks.xyn   # Polígonos normalizados (0..1)

      for i in range(len(masks_data)):
        cls_id = int(r.boxes.cls[i])
        cls_name = r.names[cls_id]
        conf = float(r.boxes.conf[i])

        # 1) Área via máscara binária (masks.data)
        mask_bin = masks_data[i].cpu().numpy()
        area_px = int(mask_bin.sum())
        area_pct = (area_px / (h_orig * w_orig)) * 100

        # 2) Polígono em pixels reais (masks.xy)
        poly_xy = masks_xy[i]
        poly_area = cv2.contourArea(poly_xy) if len(poly_xy) >= 3 else 0.0

        # 3) Polígono normalizado 0..1 (masks.xyn)
        poly_xyn = masks_xyn[i]
        amostra_xyn = poly_xyn[:2].round(3).tolist()

        print(
          f"  [{cls_name} #{i + 1}] conf={conf:.2f} | "
          f"area_mask={area_px} px ({area_pct:.2f}% da foto) | "
          f"vertices={len(poly_xy)} | area_poly={poly_area:.0f} px | "
          f"xyn[:2]={amostra_xyn}"
        )

    # Salva a imagem renderizada com as máscaras em outputs/
    annotated = r.plot()
    out_path = output_dir / f"pred_{img_name}"
    cv2.imwrite(str(out_path), annotated)
    print(f"  Salvo em: {out_path}")

if __name__ == "__main__":
  main()
