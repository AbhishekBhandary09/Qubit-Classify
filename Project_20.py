import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.utils import algorithm_globals


def load_data(n_samples=100, noise=0.15, seed=42):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    scaler = MinMaxScaler(feature_range=(0, 1.0))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


def main():
    algorithm_globals.random_seed = 42
    X_train, X_test, y_train, y_test = load_data(n_samples=100)
    sampler = StatevectorSampler()

    # --- 1. Classical Baselines ---
    linear_svm = SVC(kernel="linear").fit(X_train, y_train)
    rbf_svm = SVC(kernel="rbf").fit(X_train, y_train)

    # --- 2. Quantum Kernel SVM (QSVC) ---
    feature_map = zz_feature_map(feature_dimension=2, reps=1, entanglement="linear")
    quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)
    qsvc = QSVC(quantum_kernel=quantum_kernel)
    qsvc.fit(X_train, y_train)

    # --- 3. Variational Quantum Classifier (VQC) ---
    ansatz = real_amplitudes(num_qubits=2, reps=2)
    loss_history = []

    def tracked_optimizer(fun, x0, jac=None, bounds=None):
        def tracked_fun(params):
            val = fun(params)
            loss_history.append(val)
            return val

        return minimize(
            tracked_fun,
            x0,
            method="COBYLA",
            options={"maxiter": 200, "rhobeg": 0.5},
        )

    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=tracked_optimizer,
    )
    print("Training VQC (this may take a moment)...")
    vqc.fit(X_train, y_train)
    print(f"VQC recorded {len(loss_history)} optimization steps.")

    # --- 4. Accuracy Comparison ---
    print("\n=== Test Accuracy Comparison ===")
    print(f"Classical Linear SVM: {linear_svm.score(X_test, y_test):.2%}")
    print(f"Classical RBF SVM:    {rbf_svm.score(X_test, y_test):.2%}")
    print(f"Quantum QSVC (2q):    {qsvc.score(X_test, y_test):.2%}")
    print(f"Quantum VQC (2q):     {vqc.score(X_test, y_test):.2%}")

    # --- 5. Plot Decision Boundaries + VQC Loss Curve ---
    xx, yy = np.meshgrid(np.linspace(-0.1, 1.05, 25), np.linspace(-0.1, 1.05, 25))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    models = [
        ("Classical RBF SVM", rbf_svm, axes[0, 0]),
        ("Quantum QSVC", qsvc, axes[0, 1]),
        ("Quantum VQC", vqc, axes[1, 0]),
    ]

    for title, model, ax in models:
        Z = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.35, cmap="coolwarm")
        ax.scatter(
            X_train[:, 0],
            X_train[:, 1],
            c=y_train,
            cmap="coolwarm",
            edgecolor="k",
            label="Train",
        )
        ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=y_test,
            cmap="coolwarm",
            marker="^",
            s=70,
            edgecolor="k",
            label="Test",
        )
        ax.set_title(title)
        ax.set_xlabel("Scaled Feature 1")
        ax.set_ylabel("Scaled Feature 2")
        ax.set_xlim(-0.1, 1.05)
        ax.set_ylim(-0.1, 1.05)
        ax.legend()

    if loss_history:
        axes[1, 1].plot(loss_history, color="purple", linewidth=2)
        axes[1, 1].set_title("VQC Training Loss (COBYLA)")
        axes[1, 1].set_xlabel("Evaluation Step")
        axes[1, 1].set_ylabel("Objective Loss")
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(
            0.5, 0.5, "No loss values logged.", ha="center", va="center", fontsize=11
        )
        axes[1, 1].set_title("VQC Training Loss (COBYLA)")

    plt.tight_layout()
    plt.savefig("quantum_ml_comparison.png", dpi=150)
    print("Saved plot to quantum_ml_comparison.png")


if __name__ == "__main__":
    main()
