"""
Noise model for the quantum classifier simulation.
"""

from qiskit_aer.noise import NoiseModel, depolarizing_error

def get_noise_model() -> NoiseModel:
    """
    Builds a depolarizing noise model.
    Single-qubit gate error: 1% (0.01)
    Two-qubit gate error: 2% (0.02)
    
    Returns:
        qiskit_aer.noise.NoiseModel: The constructed noise model.
    """
    noise_model = NoiseModel()
    
    # Errors probabilities
    p_1q = 0.01  # 1% single-qubit error
    p_2q = 0.02  # 2% two-qubit error
    
    # Depolarizing errors
    error_1q = depolarizing_error(p_1q, 1)
    error_2q = depolarizing_error(p_2q, 2)
    
    # Add errors to the model for standard gate sets
    # We apply them to common single and two qubit gates
    noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3', 'rx', 'ry', 'rz', 'h'])
    noise_model.add_all_qubit_quantum_error(error_2q, ['cx', 'cz', 'cp'])
    
    return noise_model

if __name__ == "__main__":
    nm = get_noise_model()
    print("Noise Model successfully created.")
    print(nm)
