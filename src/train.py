# src/train.py
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
from src.data import ShakespeareDataset
from src.model import TransformerLM


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=2)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--block_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--ablation', action='store_true', help='Run ablation study (no positional encoding)')
    args = parser.parse_args()

    # Ensure results dir
    os.makedirs('../results', exist_ok=True)

    # Shared setup
    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    dataset = ShakespeareDataset('../data/tiny_shakespeare.txt', block_size=args.block_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Run both experiments
    experiments = [
        {"name": "full", "use_pos_encoding": True},
        {"name": "no_pe", "use_pos_encoding": False}
    ]

    all_batch_losses = {}

    for exp in experiments:
        print(f"\n=== Running experiment: {exp['name']} ===")
        # Hack: modify model to disable PE
        from src.model import TransformerLM
        model = TransformerLM(
            vocab_size=dataset.vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            max_len=args.block_size
        ).to(args.device)

        # Disable positional encoding if needed
        if not exp["use_pos_encoding"]:
            model.pos_encoding = torch.zeros_like(model.pos_encoding)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=args.lr)

        batch_losses = []
        model.train()
        for epoch in range(args.epochs):
            for batch_idx, (x, y) in enumerate(dataloader):
                x, y = x.to(args.device), y.to(args.device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
                # >>> 新增：显示训练进度 <<<
                if batch_idx % 100 == 0:
                    print(
                        f"[{exp['name']}] Epoch {epoch + 1}/{args.epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        all_batch_losses[exp["name"]] = batch_losses

        # Save model checkpoint for this experiment
        torch.save(model.state_dict(), f'../results/model_{exp["name"]}.pth')
        print(f"Saved {exp['name']} model to ../results/model_{exp['name']}.pth")

        # Save individual results
        with open(f'../results/train_losses_{exp["name"]}.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Batch', 'Loss'])
            for i, loss_val in enumerate(batch_losses, start=1):
                writer.writerow([i, loss_val])
        print(f"Saved {exp['name']} losses to ../results/train_losses_{exp['name']}.csv")

    # Plot comparison
    plt.figure(figsize=(12, 6))
    for name, losses in all_batch_losses.items():
        label = "With Positional Encoding" if name == "full" else "Without Positional Encoding"
        plt.plot(range(1, len(losses) + 1), losses, label=label, alpha=0.7, linewidth=0.8)
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.title('Ablation Study: Effect of Positional Encoding')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('../results/loss_curve_ablation.png', dpi=150)
    print("Ablation comparison saved to ../results/loss_curve_ablation.png")


if __name__ == "__main__":
    train()
