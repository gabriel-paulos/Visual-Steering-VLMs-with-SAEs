import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple

# --- Dummy Classes/Types (Must be implemented in your environment) ---
# Assuming your SAE and Classifier models are loaded elsewhere.
class SaeModel:
    """Represents the loaded Sparse Autoencoder for a specific layer."""
    def __init__(self, encoder_weight: torch.Tensor, activation_fn):
        self.encoder_weight = encoder_weight
        self.activation_fn = activation_fn

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The SAE function from the cache code: z = ReLU(W_enc * x)."""
        # NOTE: This assumes x is the residual stream activation, NOT the SAE activation.
        # However, for this pipeline, we assume x_q is the *SAE activation vector* z.
        # We will assume that 'x' in this class *is* the SAE activation for simplicity.
        return x # In this pipeline, x_q is already the SAE activation.

class ClassifierModel(torch.nn.Module):
    """The final classification head of the LLava model."""
    @torch.no_grad()
    def predict_label(self, x: torch.Tensor) -> int:
        """Returns the pseudo-label (highest probability class index)."""
        # Placeholder: Implement your model's classification logic here.
        # Example: logits = self(x); label = logits.argmax(-1).item()
        return torch.randint(0, 100, (1,)).item() # Random label for example

class VectorDB:
    """Simulates the Faiss/vector index of cached SAE activations."""
    def __init__(self, cached_sae_activations: torch.Tensor, metadata: List[Dict]):
        # In a real setup, this would be a Faiss index for fast search.
        self.activations = cached_sae_activations
        self.metadata = metadata
        self.num_examples = len(cached_sae_activations)

    def search_knn(self, query_vec: torch.Tensor, N: int) -> Tuple[torch.Tensor, List[int]]:
        """Retrieves N nearest neighbors using cosine similarity."""
        # Simple, slow cosine similarity for demonstration:
        similarity = F.cosine_similarity(query_vec.unsqueeze(0), self.activations)
        top_N_values, top_N_indices = torch.topk(similarity, N)
        return self.activations[top_N_indices], top_N_indices.tolist()

# --- VS2++ Implementation ---

class VS2PlusPlusSteering:
    """
    Implements the core VS2++ RAG pipeline for contrastive steering
    at test time using cached SAE activations.
    """
    def __init__(self, 
                 vector_db: VectorDB, 
                 sae: SaeModel, 
                 classifier: ClassifierModel,
                 N_neighbors: int, 
                 lambda_steer: float, 
                 k_top_features: int): # k' from the text
        
        self.db = vector_db
        self.sae = sae
        self.classifier = classifier
        self.N = N_neighbors        # N: Number of nearest neighbors to retrieve
        self.lambda_steer = lambda_steer # \lambda: Steering magnitude
        self.k_top_features = k_top_features # k': Number of features to use for VS2 vector

    def _compute_vs2_vector(self, sae_activation: torch.Tensor) -> torch.Tensor:
        """
        Implements the core VS2 concept: identifying and isolating the top features.
        This corresponds to acquiring v_ip or v_jn.
        
        The steering vector v is a sparse vector where only the top-k_top_features
        are non-zero, using the feature's activation magnitude.
        """
        # Find the top k_top_features with the highest activations (z)
        top_values, top_indices = torch.topk(sae_activation, self.k_top_features)
        
        # Create a zero vector in the feature space
        steering_vector = torch.zeros_like(sae_activation)
        
        # Set the top feature dimensions to their activation magnitude (concept steering)
        steering_vector[top_indices] = top_values
        
        return steering_vector

    @torch.no_grad()
    def run_vs2_plus_plus(self, query_sae_activation: torch.Tensor) -> torch.Tensor:
        """
        Executes the full VS2++ pipeline for a single query.
        
        Args:
            query_sae_activation (torch.Tensor): The SAE activation vector of the query (x_q).
            
        Returns:
            torch.Tensor: The contrastively steered query embedding (x^_q).
        """
        x_q = query_sae_activation.squeeze() # Ensure shape is [D_SAE]

        # 1. Retrieval: Find N nearest neighbors
        # N_x: [N, D_SAE] tensor of neighbor activations
        # N_indices: List of original indices in the cached dataset
        N_x, N_indices = self.db.search_knn(x_q, self.N)
        
        # 2. Pseudo-Labeling
        y_q_hat = self.classifier.predict_label(x_q)
        
        # Initialize groups
        S_plus_x: List[torch.Tensor] = []
        S_minus_x: List[torch.Tensor] = []

        # 3. Construct Contrastive Groups (S+ and S-)
        for x_i in N_x:
            y_i_hat = self.classifier.predict_label(x_i)
            if y_i_hat == y_q_hat:
                S_plus_x.append(x_i)
            else:
                S_minus_x.append(x_i)

        if not S_plus_x:
            print("Warning: No positive neighbors found. Skipping steering.")
            return x_q # Skip steering if no positive anchor can be formed
        
        # 4. Selective Steering Computation
        
        # A. Positive Anchor (\bar{v}_p)
        V_p: List[torch.Tensor] = [self._compute_vs2_vector(x_i) for x_i in S_plus_x]
        v_bar_p = torch.stack(V_p).mean(dim=0) # Eq. 15

        # B. Negative Anchor (\bar{v}_n)
        if S_minus_x:
            V_n: List[torch.Tensor] = [self._compute_vs2_vector(x_j) for x_j in S_minus_x]
            v_bar_n = torch.stack(V_n).mean(dim=0) # Eq. 16
        else:
            print("Note: No negative neighbors found. Negative anchor is zero.")
            v_bar_n = torch.zeros_like(v_bar_p)

        # C. Contrastive Steering Vector (v)
        v = v_bar_p - v_bar_n # Eq. 17

        # 5. Apply Steering and Re-normalize
        x_q_steered = x_q + self.lambda_steer * v # Eq. 18 (addition)
        
        # Re-normalization (Eq. 18, normalization part)
        x_q_norm = torch.linalg.norm(x_q)
        x_q_steered = x_q_steered * (x_q_norm / torch.linalg.norm(x_q_steered))

        return x_q_steered

# --- Example Usage (Test-Time Simulation) ---

if __name__ == '__main__':
    # --- Setup Constants ---
    D_SAE = 4096  # Dimension of the SAE feature space
    M_CACHE = 10000 # Size of the cached dataset
    N_NEIGHBORS = 20 # N in the paper
    LAMBDA_STEER = 0.5 # \lambda hyperparameter
    K_TOP_FEATURES = 10 # k' for the VS2 vector

    # --- 1. Load Data/Models ---
    
    # Simulate Cached Data (Output of your initial script)
    cached_sae_activations = torch.rand(M_CACHE, D_SAE)
    cached_metadata = [{'id': i, 'label': torch.randint(0, 100, (1,)).item()} for i in range(M_CACHE)]
    
    # Initialize Vector DB
    db = VectorDB(cached_sae_activations, cached_metadata)
    
    # Initialize Models
    sae_model = SaeModel(None, F.relu)
    classifier_model = ClassifierModel()
    
    # Simulate a new query's SAE activation vector
    # This would come from running a new image through LLava -> SAE
    query_sae_activation = torch.rand(D_SAE) * 5 # A positive-only, sparse-ish vector

    # --- 2. Initialize and Run Pipeline ---
    
    vs2_pp_pipeline = VS2PlusPlusSteering(
        vector_db=db,
        sae=sae_model,
        classifier=classifier_model,
        N_neighbors=N_NEIGHBORS,
        lambda_steer=LAMBDA_STEER,
        k_top_features=K_TOP_FEATURES
    )

    print(f"Original norm of x_q: {torch.linalg.norm(query_sae_activation):.4f}")
    
    # Execute the RAG steering process
    steered_embedding = vs2_pp_pipeline.run_vs2_plus_plus(query_sae_activation)

    # --- 3. Final Result ---
    
    print("-" * 30)
    print(f"Query Pseudo-Label: {classifier_model.predict_label(query_sae_activation)}")
    
    # Check if the norm was preserved
    print(f"Steered norm of x^_q: {torch.linalg.norm(steered_embedding):.4f}")
    
    # Check the change in the embedding (the steering effect)
    change = torch.linalg.norm(steered_embedding - query_sae_activation)
    print(f"L2 distance (Steering Magnitude): {change:.4f}")
    
    # Use steered embedding for final classification
    final_label = classifier_model.predict_label(steered_embedding)
    print(f"Final Steered Pseudo-Label: {final_label}")