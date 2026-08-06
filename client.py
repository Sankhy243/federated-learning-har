import flwr as fl
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from model import HAR_LSTM
from dataset import get_dataloaders


def train(model, dataloader, optimizer, criterion, device, epochs=1):
    """Pure PyTorch training loop with Differential Privacy support."""
    model.train()
    total_loss = 0.0

    for _ in range(epochs):
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

    avg_loss = total_loss / max(len(dataloader), 1)
    return avg_loss


class IoTClient(NumPyClient):
    def __init__(self, dataloader, client_id, learning_rate=0.01):
        self.client_id = client_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Ensure model is compliant with Opacus DP
        raw_model = HAR_LSTM().to(self.device)
        if not ModuleValidator.is_valid(raw_model):
            raw_model = ModuleValidator.fix(raw_model).to(self.device)

        self.dataloader = dataloader
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(raw_model.parameters(), lr=learning_rate)

        # Attach Differential Privacy Engine
        self.privacy_engine = PrivacyEngine()
        self.model, self.optimizer, self.dataloader = self.privacy_engine.make_private(
            module=raw_model,
            optimizer=self.optimizer,
            data_loader=self.dataloader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )

    def _get_target_module(self):
        """Unwraps Opacus GradSampleModule to ensure state dict keys match server."""
        return getattr(self.model, "_module", self.model)

    def get_parameters(self, config):
        target = self._get_target_module()
        return [val.cpu().numpy() for _, val in target.state_dict().items()]

    def set_parameters(self, parameters):
        target = self._get_target_module()
        params_dict = zip(target.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v, device=self.device) for k, v in params_dict}
        target.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        # Update learning rate if provided by LLM agent from Server
        if "lr" in config:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = config["lr"]

        avg_loss = train(
            model=self.model,
            dataloader=self.dataloader,
            optimizer=self.optimizer,
            criterion=self.criterion,
            device=self.device,
            epochs=1,
        )

        print(f"[Client {self.client_id}] Training finished. Avg Loss: {avg_loss:.4f}")
        return (
            self.get_parameters(config={}),
            len(self.dataloader.dataset),
            {"loss": avg_loss},
        )


def client_fn(context: Context) -> fl.client.Client:
    """Factory function initializing client based on context node configuration."""
    partition_id = context.node_config.get("partition-id", 0)
    num_partitions = context.run_config.get("num-partitions",10)
    learning_rate = context.run_config.get("learning-rate", 0.01)

    # Unpack the tuple returned by dataset.py
    client_loaders, _ = get_dataloaders(num_clients=num_partitions)
    client_loader = client_loaders[int(partition_id)]

    return IoTClient(
        dataloader=client_loader, client_id=partition_id, learning_rate=learning_rate
    ).to_client()


# Flower ClientApp definition
app = ClientApp(client_fn=client_fn)