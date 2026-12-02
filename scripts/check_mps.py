import sys
import torch
import ultralytics

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"Ultralytics: {ultralytics.__version__}")
print(f"MPS compilado no PyTorch: {torch.backends.mps.is_built()}")
print(f"MPS disponível neste Mac: {torch.backends.mps.is_available()}")

if torch.backends.mps.is_available():
    device = torch.device("mps")
    x = torch.randn((1000, 1000), device=device)
    y = x @ x
    print(f"Teste de multiplicação na GPU MPS concluído! Device do resultado: {y.device}")
else:
    print("AVISO: MPS não está disponível.")