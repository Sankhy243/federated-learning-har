import torch
import torch.nn as nn
import flwr as fl
from typing import Dict, List, Tuple
from flwr.common import Context, Metrics
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from opacus.validators import ModuleValidator

from model import HAR_LSTM
from dataset import get_dataloaders  # <--- Import original dataset function
from llm_agent import AgenticOptimizer

# Global tracking
agent = AgenticOptimizer()
global_loss_history = []


def fit_config(server_round: int) -> Dict:
    print(f"\n--- [Server] Starting FL Round {server_round} ---")
    return {"lr": agent.current_lr}


def aggregate_fit_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    if not metrics:
        return {}
    
    losses = [m["loss"] for _, m in metrics]
    avg_loss = sum(losses) / len(losses)
    global_loss_history.append(avg_loss)
    
    print(f"[Server] Aggregated Training Loss: {avg_loss:.4f}")
    
    # LLM Agent reasoning
    round_num = len(global_loss_history)
    agent.reason(round_num, global_loss_history)
    
    return {"loss": avg_loss}


def get_evaluate_fn(num_clients: int):
    """Uses the test_loader from original dataset.py for global evaluation."""
    _, test_loader = get_dataloaders(num_clients=num_clients)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def evaluate(server_round: int, parameters: fl.common.NDArrays, config: dict):
        model = HAR_LSTM().to(device)
        if not ModuleValidator.is_valid(model):
            model = ModuleValidator.fix(model).to(device)

        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v, device=device) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)
        
        model.eval()
        total_loss, correct = 0.0, 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                total_loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        accuracy = correct / len(test_loader.dataset)
        avg_loss = total_loss / len(test_loader)
        print(f"[Server Round {server_round}] Test Accuracy: {accuracy:.4f}, Test Loss: {avg_loss:.4f}")
        return avg_loss, {"accuracy": accuracy}

    return evaluate


def server_fn(context: Context) -> ServerAppComponents:
    num_rounds = context.run_config.get("num-server-rounds", 5)
    num_partitions = context.run_config.get("num-partitions", 10)
    
    init_model = HAR_LSTM()
    if not ModuleValidator.is_valid(init_model):
        init_model = ModuleValidator.fix(init_model)

    ndarrays = [val.cpu().numpy() for _, val in init_model.state_dict().items()]
    initial_parameters = fl.common.ndarrays_to_parameters(ndarrays)

    strategy = FedAvg(
        fraction_fit=1.0,   
        min_fit_clients=num_partitions,
        min_available_clients=num_partitions,
        initial_parameters=initial_parameters,
        on_fit_config_fn=fit_config,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
        evaluate_fn=get_evaluate_fn(num_clients=num_partitions),
    )

    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)


app = ServerApp(server_fn=server_fn)