"""
Main script to run FLIPS experiments
"""

import sys
import os
import yaml
import argparse
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from datetime import datetime
from sklearn.metrics import confusion_matrix

#avoiding log clutter from tensorflow with gpu
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
#avoiding to  use more than one gpu
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")


# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model import build_cnn, compile_model
from data import create_tf_datasets, load_dataset_noniid
from compression import validate_config
from client import FLIPSClient
from server import FLIPSServer
from simulation import run_federated_learning

def load_config(config_path='configs/config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_metrics(server, output_path='results/metrics.npy'):
    """Save training metrics."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, server.round_metrics)
    print(f"\nMetrics saved to {output_path}")


def plot_results(server, output_path='results/plots'):
    """Plot training results."""
    os.makedirs(output_path, exist_ok=True)

    metrics = server.round_metrics
    rounds = [m['round'] for m in metrics]
    test_acc = [m['test_accuracy'] for m in metrics]
    test_loss = [m['test_loss'] for m in metrics]

    # Accuracy plot
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(rounds, test_acc, 'b-', linewidth=2)
    plt.xlabel('Round')
    plt.ylabel('Test Accuracy')
    plt.title('FLIPS - Test Accuracy vs Rounds')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(rounds, test_loss, 'r-', linewidth=2)
    plt.xlabel('Round')
    plt.ylabel('Test Loss')
    plt.title('FLIPS - Test Loss vs Rounds')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'training_curves.png'), dpi=150)
    print(f"Plots saved to {output_path}/training_curves.png")
    plt.close()


def build_confusion_matrix_payload(model, test_data, dataset_name, num_classes, algorithm, round_num):
    """Build the final-round confusion matrix payload for one algorithm."""
    X_test, y_test = test_data
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    labels = list(range(num_classes))
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    return {
        'algorithm': algorithm,
        'round': round_num,
        'dataset': dataset_name,
        'labels': labels,
        'confusion_matrix': matrix.tolist(),
    }


def convert_numpy(obj):
    """Convert numpy objects into JSON-serializable Python types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def create_run_directory(config, root=Path('new_results')):
    """Create a readable run directory without overwriting previous runs."""
    method = validate_config(config)
    alpha = str(float(config['alpha_dirichlet']))
    stem = f"run_{method}_{alpha}"
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    counter = 1
    while True:
        candidate = root / (stem if counter == 1 else f"{stem}_{counter}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            counter += 1


def resolve_output_path(results_dir, filename):
    """Avoid overwriting existing result files by appending a numeric suffix."""
    candidate = results_dir / filename
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    counter = 2

    while True:
        next_candidate = results_dir / f"{stem}_{counter}{suffix}"
        if not next_candidate.exists():
            return next_candidate
        counter += 1


def save_json(payload, output_path):
    """Write one JSON payload using the project numpy serializer."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=4, default=convert_numpy)


def save_algorithm_results(results_dir, algorithm, metrics, confusion_payload=None, finished_at=None):
    """Persist one algorithm's completed outputs immediately after it finishes."""
    finished_at = finished_at or datetime.now()
    timestamp_suffix = finished_at.strftime("%d%m_%H")

    metrics_name = f"metrics_{algorithm}_{timestamp_suffix}.json"
    metrics_path = resolve_output_path(results_dir, metrics_name)
    save_json({algorithm: metrics}, metrics_path)
    print(f"Saved partial metrics to {metrics_path}")

    if confusion_payload is None:
        return

    confusion_name = f"confusion_matrix_{algorithm}_{timestamp_suffix}.json"
    confusion_path = resolve_output_path(results_dir, confusion_name)
    save_json(confusion_payload, confusion_path)
    print(f"Saved partial confusion matrix to {confusion_path}")


def save_combined_results(results_dir, results, confusion_payloads):
    """Persist the full post-run consolidated outputs."""
    out_file = results_dir / "metrics.json"
    save_json(results, out_file)
    print(f"Saved comparative metrics to {out_file}")

    single_algorithm = len(confusion_payloads) == 1
    for algo, payload in confusion_payloads.items():
        filename = "final_confusion_matrix.json" if single_algorithm else f"final_confusion_matrix_{algo}.json"
        matrix_file = results_dir / filename
        save_json(payload, matrix_file)
        print(f"Saved final confusion matrix to {matrix_file}")


def main(args):
    """Main experiment runner with Algorithm Comparison."""
    print("=" * 70)
    print("Federated learning with selected compression")
    print("=" * 70)

    # Load config
    base_config = load_config(args.config)
    base_config['training_pipeline'] = validate_config(base_config)
    print(f"Training pipeline: {base_config['training_pipeline']}")

    # Override with command line args
    if args.rounds:
        base_config['num_rounds'] = args.rounds
    if args.clients:
        base_config['num_clients'] = args.clients
    if args.epochs:
        base_config['local_epochs'] = args.epochs
    if args.clients_per_round:
        base_config['clients_per_round'] = args.clients_per_round
    if args.mu:
        base_config['mu'] = args.mu

    # Set random seeds
    np.random.seed(base_config['random_seed'])
    import tensorflow as tf
    tf.random.set_seed(base_config['random_seed'])

    # GPU memory control

    # Restrict TensorFlow to only take the VRAM it actually needs
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    # Load data ONCE so partitions are identical for comparison
    run_config = base_config.copy()

    # Determine input shape based on dataset
    
    if run_config['dataset'] == 'cifar10' or run_config['dataset'] == 'cifar100':

        model_input_shape = (32, 32, 3)

        if run_config['dataset'] == 'cifar10':
            num_classes = 10
        else:
            num_classes = 100

    elif run_config['dataset'] == 'fashion_mnist':

        #model_input_shape = (28, 28, 1)
        #shape is kept the same as CIFAR as the dataset is padded to be like it to avoid model changes
        model_input_shape = (32, 32, 3)

        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {run_config['dataset']}")

    print("\nLoading and partitioning data (Shared across algorithms)...")

    raw_client_data, test_data, stats = load_dataset_noniid(run_config['dataset'], num_clients=run_config['num_clients'], alpha=run_config['alpha_dirichlet'], seed=run_config['random_seed'], num_classes=num_classes)

    results_dir = create_run_directory(base_config)
    base_config['run_output_dir'] = str(results_dir)
    save_json(base_config, results_dir / 'config.json')
    
    # Init Results Storage
    results = {}
    confusion_payloads = {}

    
    
    # Define algorithms to run
    # Comparison: FLIPS vs FedAvg vs FedBuff vs FedProx vs FedLama
    #algorithms = ['flips', 'fedavg', 'fedbuff', 'fedprox', 'fedlama']
    algorithms = ['fedavg', 'fedbuff']
    
    for algo in algorithms:
        print(f"\n" + "#" * 60)
        print(f"RUNNING ALGORITHM: {algo.upper()}")
        print("#" * 60)
        
        # Reset config for this run
        run_config = base_config.copy()
        run_config['algorithm'] = algo
        
        # Re-initialize model (clean slate)
        
            
        print(f"Building fresh model for {algo}...")

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(run_config['random_seed'])
        tf_client_datasets = create_tf_datasets(raw_client_data, batch_size=run_config['batch_size'], augment=True)
        model = build_cnn(num_classes=num_classes, input_shape=model_input_shape)

        model = compile_model(model, learning_rate=run_config['learning_rate'])
        
        # Re-initialize clients with same data
        clients = []
        for client_id, data in tf_client_datasets.items():
            client = FLIPSClient(client_id, data, model, run_config)
            clients.append(client)
            
        print(f"Initialized {len(clients)} clients.")
        
        # Re-initialize server
        server = FLIPSServer(model, run_config)
        
        # Run FL
        server = run_federated_learning(clients, server, test_data, run_config)
        
        # Store metrics
        results[algo] = server.round_metrics
        confusion_payload = None

        if server.round_metrics:
            confusion_payload = build_confusion_matrix_payload(
                server.global_model,
                test_data,
                run_config['dataset'],
                num_classes,
                algo,
                server.round_metrics[-1]['round'],
            )
            confusion_payload['training_pipeline'] = run_config['training_pipeline']
            confusion_payloads[algo] = confusion_payload

        save_algorithm_results(
            results_dir,
            algo,
            server.round_metrics,
            confusion_payload=confusion_payload,
            finished_at=datetime.now(),
        )
        
    print(f"\n{'='*60}")
    print("ALL EXPERIMENTS COMPLETED")
    print(f"{'='*60}")
    
    save_combined_results(results_dir, results, confusion_payloads)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run FLIPS experiments')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--rounds', type=int, default=None,
                       help='Override number of rounds')
    parser.add_argument('--clients', type=int, default=None,
                       help='Override number of clients')
    # Output arg is less relevant now as we force results/metrics.json for the plotting script
    parser.add_argument('--output', type=str, default='results/metrics.json',
                       help='Path to save metrics (not used in new loop structure)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override local epochs')
    parser.add_argument('--clients_per_round', type=int, default=None,
                       help='Override clients per round')
    parser.add_argument('--mu', type=float, default=0.01,
                       help='Proximal term parameter for FedProx')

    args = parser.parse_args()
    main(args)
