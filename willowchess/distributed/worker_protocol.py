from typing import Protocol, runtime_checkable, Any, List, Dict


@runtime_checkable
class WorkerProtocol(Protocol):
    """Interface for self-play workers (local or distributed)."""
    
    def get_model_version(self) -> int:
        """Get the current model version loaded by the worker.
        
        Returns:
            The version number of the model.
        """
        ...
        
    def update_model(self, checkpoint_path: str) -> None:
        """Update the worker's model from a checkpoint.
        
        Args:
            checkpoint_path: Path to the new model checkpoint.
        """
        ...
        
    def generate_games(self, num_games: int) -> List[Any]:
        """Generate self-play games.
        
        Args:
            num_games: Number of games to play.
            
        Returns:
            A list of generated games (training examples).
        """
        ...


@runtime_checkable  
class TrainerProtocol(Protocol):
    """Interface for the training coordinator."""
    
    def submit_games(self, games: List[Any]) -> None:
        """Submit generated games to the trainer.
        
        Args:
            games: A list of games (training examples) from a worker.
        """
        ...
        
    def get_latest_model_path(self) -> str:
        """Get the path to the latest trained model.
        
        Returns:
            The path to the latest model checkpoint.
        """
        ...
        
    def get_training_status(self) -> Dict[str, Any]:
        """Get the current training status.
        
        Returns:
            A dictionary containing training metrics and status.
        """
        ...


class LocalWorker:
    """Local in-process implementation of WorkerProtocol."""
    
    def __init__(self):
        """Initialise the local worker."""
        self.version = 0
        self.model_path = ""
        
    def get_model_version(self) -> int:
        """Get the current model version."""
        return self.version
        
    def update_model(self, checkpoint_path: str) -> None:
        """Update the worker's model."""
        self.model_path = checkpoint_path
        self.version += 1
        
    def generate_games(self, num_games: int) -> List[Any]:
        """Generate self-play games locally.
        
        Args:
            num_games: Number of games to play.
            
        Returns:
            An empty list for now (stub implementation).
        """
        # Stub implementation
        return []
