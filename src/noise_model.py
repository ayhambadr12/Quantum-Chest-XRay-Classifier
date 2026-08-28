"""
Noise model for the quantum classifier simulation.

Simulates realistic IBMQ-like hardware noise with depolarizing errors.
"""

from qiskit_aer.noise import NoiseModel, depolarizing_error


def get_noise_model() -> NoiseModel:
    """
    Builds a depolarizing noise model simulating realistic quantum hardware.

    Error rates:
        Single-qubit gate error: 1% (0.01)
        Two-qubit gate error: 2% (0.02)

    Gate coverage includes both legacy (u1/u2/u3) and modern (rx/ry/rz/sx/x)
    Qiskit basis gates to ensure noise is applied regardless of transpilation.

    Returns:
        qiskit_aer.noise.NoiseModel: The constructed noise model.
    """
    noise_model = NoiseModel()

    p_1q = 0.01
    p_2q = 0.02

    error_1q = depolarizing_error(p_1q, 1)
    error_2q = depolarizing_error(p_2q, 2)

    single_qubit_gates = [
        'u1', 'u2', 'u3',
        'rx', 'ry', 'rz',
        'h', 'x', 'y', 'z',
        'sx', 'sxdg',
        's', 'sdg', 't', 'tdg',
        'id'
    ]

    two_qubit_gates = [
        'cx', 'cz', 'cp',
        'ecr',
        'swap',
    ]

    noise_model.add_all_qubit_quantum_error(error_1q, single_qubit_gates)
    noise_model.add_all_qubit_quantum_error(error_2q, two_qubit_gates)

    return noise_model


if __name__ == "__main__":
    nm = get_noise_model()
    print("Noise Model successfully created.")
    print(f"Basis gates with noise: {nm.basis_gates}")
    print(nm)
