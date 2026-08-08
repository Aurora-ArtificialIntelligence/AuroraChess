import math
from typing import Dict, Optional, Tuple
import chess

class MCTSNode:
    """A node in the MCTS search tree."""
    
    __slots__ = [
        'visit_count', 'total_value', 'prior', 'children',
        'parent', 'move', 'is_terminal', 'terminal_value', 'depth'
    ]
    
    def __init__(self, prior: float = 0.0, move: Optional[chess.Move] = None,
                 parent: Optional['MCTSNode'] = None, depth: int = 0):
        """Initialise a new MCTS node.
        
        Args:
            prior: The prior probability of this node's action from the neural network.
            move: The move that led to this node.
            parent: The parent node in the search tree.
            depth: Depth of this node in the search tree (root is 0).
        """
        self.visit_count: int = 0
        self.total_value: float = 0.0  # W(s,a) - sum of values
        self.prior: float = prior       # P(s,a) - from neural network
        self.children: Dict[chess.Move, 'MCTSNode'] = {}
        self.parent: Optional['MCTSNode'] = parent
        self.move: Optional[chess.Move] = move
        self.is_terminal: bool = False
        self.terminal_value: Optional[float] = None
        self.depth: int = depth

    def get_max_depth(self) -> int:
        """Get maximum depth of the search tree rooted at this node."""
        if not self.children:
            return self.depth
        return max(child.get_max_depth() for child in self.children.values())

    @property
    def q_value(self) -> float:
        """Mean action value Q(s,a) = W(s,a) / N(s,a)."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count
    
    def is_expanded(self) -> bool:
        """Check if this node has been expanded (has children)."""
        return bool(self.children)
    
    def select_child(self, c_puct: float, fpu_value: float = -1.0) -> Tuple[chess.Move, 'MCTSNode']:
        """Select child using PUCT formula.
        
        Args:
            c_puct: Exploration constant.
            fpu_value: First play urgency value for unvisited nodes.
            
        Returns:
            A tuple of (selected_move, selected_child_node).
        """
        best_score = -float('inf')
        best_move = None
        best_child = None
        
        # Calculate sqrt of sum of visit counts of all children
        parent_visits = max(1, self.visit_count - 1)  # N(s)
        exploration_factor = c_puct * math.sqrt(parent_visits)
        
        for move, child in self.children.items():
            if child.visit_count > 0:
                q = child.total_value / child.visit_count
            else:
                q = fpu_value
                
            u = exploration_factor * child.prior / (1 + child.visit_count)
            score = q + u
            
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child
                
        if __debug__:
            # Best move and child cannot be None since this is only called on expanded nodes
            assert best_move is not None
            assert best_child is not None
        
        return best_move, best_child
