import torch


def transform_log_softmax(
    sim_matrix: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    '''
    Aplica log-softmax por linha, convertendo similaridades em log-probabilidades relativas.
    O parâmetro tau controla a concentração: valores menores favorecem as maiores similaridades.
    '''
    if tau <= 0.0:
        raise ValueError("tau must be positive")

    return torch.log_softmax(sim_matrix / tau, dim=1)
