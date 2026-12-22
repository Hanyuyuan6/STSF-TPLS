import torch
import time

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def measure_inference_time(model, input_len, device='cuda', num_runs=50):
    model.eval()
    model = model.to(device)
    dummy = torch.randn(1, input_len).to(device)

    for _ in range(10):  # warm-up
        with torch.no_grad():
            _ = model(dummy)

    if torch.cuda.is_available() and 'cuda' in str(device):
        torch.cuda.synchronize()  # wait for the GPU before reading the clock

    t0 = time.time()

    for _ in range(num_runs):
        with torch.no_grad():
            _ = model(dummy)

    if torch.cuda.is_available() and 'cuda' in str(device):
        torch.cuda.synchronize()

    return (time.time() - t0) / num_runs * 1000.0  # ms