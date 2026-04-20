
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import numpy as np
import os


class PrunableLinear(nn.Module):
    """
    A custom linear layer augmented with learnable gate parameters.

    For each weight w_ij, we have a corresponding gate_score g_ij.
    The gate is computed as: gate = sigmoid(gate_score)  ∈ (0, 1)
    The effective weight is:  pruned_weight = weight * gate

    During training, an L1 sparsity penalty encourages gates → 0,
    effectively "pruning" the corresponding weights out of the network.

    Gradients flow correctly through both `weight` and `gate_scores`
    because all operations (sigmoid, element-wise multiply, linear) are
    differentiable and tracked by PyTorch's autograd engine.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

       
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        gates = torch.sigmoid(self.gate_scores)

        
        pruned_weights = self.weight * gates

     
        return x.matmul(pruned_weights.t()) + self.bias

    def get_gates(self) -> torch.Tensor:
        
        return torch.sigmoid(self.gate_scores).detach().cpu().flatten()

    def sparsity_level(self, threshold: float = 1e-2) -> float:
    
        gates = self.get_gates()
        pruned = (gates < threshold).sum().item()
        return pruned / gates.numel()




class SelfPruningNet(nn.Module):
    

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        self.layers = nn.Sequential(
            PrunableLinear(3072, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),

            PrunableLinear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),

            PrunableLinear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),

            PrunableLinear(256, 10),   # Output layer — 10 CIFAR-10 classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        return self.layers(x)

    def prunable_layers(self):
       
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def sparsity_loss(self) -> torch.Tensor:
        
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            total = total + gates.abs().sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        
        pruned_count = 0
        total_count  = 0
        for layer in self.prunable_layers():
            gates = layer.get_gates()
            pruned_count += (gates < threshold).sum().item()
            total_count  += gates.numel()
        return 100.0 * pruned_count / total_count if total_count > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Returns all gate values (from all layers) as a single numpy array."""
        all_gates = []
        for layer in self.prunable_layers():
            all_gates.append(layer.get_gates().numpy())
        return np.concatenate(all_gates)



def get_cifar10_loaders(batch_size: int = 128):
    
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True,  download=True, transform=train_transform)
    test_dataset  = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(
        test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, lam, device):
    
    model.train()
    total_loss_sum   = 0.0
    cls_loss_sum     = 0.0
    sparsity_loss_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        
        logits = model(images)

        
        cls_loss = criterion(logits, labels)

     
        sp_loss = model.sparsity_loss()

        
        loss = cls_loss + lam * sp_loss

        
        loss.backward()
        optimizer.step()

        total_loss_sum    += loss.item()
        cls_loss_sum      += cls_loss.item()
        sparsity_loss_sum += sp_loss.item()

    n = len(loader)
    return total_loss_sum / n, cls_loss_sum / n, sparsity_loss_sum / n


@torch.no_grad()
def evaluate(model, loader, device):
    
    model.eval()
    correct = 0
    total   = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


def train_and_evaluate(lam: float, train_loader, test_loader, device,
                        num_epochs: int = 30, lr: float = 1e-3):
    
    print(f"\n{'='*55}")
    print(f"  Training with λ = {lam}")
    print(f"{'='*55}")

    model     = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    for epoch in range(1, num_epochs + 1):
        total_loss, cls_loss, sp_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, lam, device)
        scheduler.step()

        
        if epoch % 5 == 0 or epoch == 1:
            sparsity = model.overall_sparsity()
            test_acc = evaluate(model, test_loader, device)
            print(f"  Epoch {epoch:3d}/{num_epochs} | "
                  f"Total Loss: {total_loss:.4f} | "
                  f"Cls: {cls_loss:.4f} | "
                  f"Sparsity Loss: {sp_loss:.2f} | "
                  f"Test Acc: {test_acc:.2f}% | "
                  f"Sparsity: {sparsity:.1f}%")

    
    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.overall_sparsity()
    print(f"\n  ✓ Final Test Accuracy: {final_acc:.2f}%")
    print(f"  ✓ Final Sparsity Level: {final_sparsity:.1f}%")

    return final_acc, final_sparsity, model


def plot_gate_distribution(model, lam: float, save_path: str):
    
    gates = model.all_gate_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Gate Value Distribution  (λ = {lam})', fontsize=14, fontweight='bold')

    
    axes[0].hist(gates, bins=100, color='steelblue', edgecolor='white', linewidth=0.3)
    axes[0].set_xlabel('Gate Value (sigmoid output)', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('Full Gate Distribution')
    axes[0].set_xlim(0, 1)
    axes[0].axvline(x=0.01, color='red', linestyle='--', linewidth=1.5,
                    label='Pruning threshold (0.01)')
    axes[0].legend()

    axes[1].hist(gates[gates < 0.1], bins=50, color='darkorange', edgecolor='white', linewidth=0.3)
    axes[1].set_xlabel('Gate Value', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('Zoomed: Gates < 0.1  (Pruned region)')
    axes[1].axvline(x=0.01, color='red', linestyle='--', linewidth=1.5,
                    label='Pruning threshold')
    axes[1].legend()

    pruned_pct = 100.0 * (gates < 0.01).sum() / len(gates)
    fig.text(0.5, 0.01,
             f'Total weights: {len(gates):,}  |  Pruned (gate < 0.01): {pruned_pct:.1f}%',
             ha='center', fontsize=10, color='gray')

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved → {save_path}")


def print_results_table(results: list):
    
    print("\n" + "="*60)
    print("  RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Lambda':<12} {'Test Accuracy':<18} {'Sparsity Level (%)'}")
    print(f"  {'-'*10}   {'-'*14}   {'-'*18}")
    for lam, acc, sparsity in results:
        print(f"  {lam:<12}   {acc:.2f}%{'':<12}   {sparsity:.1f}%")
    print("="*60)



def main():
    os.makedirs('outputs', exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")

  
    print("\n📦 Loading CIFAR-10...")
    train_loader, test_loader = get_cifar10_loaders(batch_size=128)

    
    lambdas = [1e-5, 1e-4, 1e-3]
    NUM_EPOCHS = 30

    results      = []   
    best_model   = None
    best_lam     = None
    best_acc     = 0.0

    for lam in lambdas:
        acc, sparsity, model = train_and_evaluate(
            lam, train_loader, test_loader, device, num_epochs=NUM_EPOCHS)
        results.append((lam, acc, sparsity))

       
        if acc > best_acc:
            best_acc   = acc
            best_model = model
            best_lam   = lam

    
    print_results_table(results)

 
    print(f"\n📊 Generating gate distribution plot for best model (λ = {best_lam})...")
    plot_gate_distribution(best_model, best_lam,
                           save_path=f'outputs/gate_distribution_lambda_{best_lam}.png')

  
    print("\n📊 Generating plots for all λ values...")
    

    print("\n All done! Check the `outputs/` folder for plots.")
    print("\n Markdown Table for Report:")
    print("\n| Lambda | Test Accuracy | Sparsity Level (%) |")
    print("|--------|--------------|-------------------|")
    for lam, acc, sparsity in results:
        print(f"| {lam}   | {acc:.2f}%       | {sparsity:.1f}%              |")


if __name__ == '__main__':
    main()
