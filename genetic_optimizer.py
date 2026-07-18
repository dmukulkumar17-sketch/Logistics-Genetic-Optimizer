import numpy as np
import matplotlib.pyplot as plt

# --- 1. DATA GENERATION & ENVIRONMENT ---
def generate_delivery_nodes(num_nodes=20):
    """Generates random X, Y coordinates representing delivery locations."""
    np.random.seed(42)
    # Node 0 will act as the central distribution warehouse (Depot)
    coordinates = np.random.rand(num_nodes, 2) * 100 
    return coordinates

def calculate_distance_matrix(coords):
    """Computes Euclidean distances between all delivery points."""
    num_nodes = len(coords)
    matrix = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            matrix[i, j] = np.linalg.norm(coords[i] - coords[j])
    return matrix

# --- 2. GENETIC ALGORITHM CORE FUNCTIONS ---
def compute_route_distance(route, dist_matrix):
    """Calculates the total distance of a specific delivery route path."""
    # The route must start and end at the central warehouse (Node 0)
    full_route = [0] + list(route) + [0]
    total_dist = 0
    for i in range(len(full_route) - 1):
        total_dist += dist_matrix[full_route[i], full_route[i+1]]
    return total_dist

def initialize_population(pop_size, num_nodes):
    """Creates an initial pool of randomized delivery routes."""
    population = []
    nodes_to_route = list(range(1, num_nodes)) # Exclude the depot (0)
    for _ in range(pop_size):
        shuffled = np.random.permutation(nodes_to_route)
        population.append(shuffled)
    return population

def select_parents(population, fitness_scores, num_parents):
    """Selects the best performing routes using a Tournament Selection strategy."""
    parents = []
    pop_size = len(population)
    for _ in range(num_parents):
        # Pick 3 random routes and choose the one with the lowest distance
        candidates = np.random.choice(pop_size, 3, replace=False)
        best_candidate = candidates[np.argmin([fitness_scores[c] for c in candidates])]
        parents.append(population[best_candidate])
    return parents

def crossover(parent1, parent2):
    """Combines two routes using Ordered Crossover (OX) to avoid duplicate stops."""
    size = len(parent1)
    start, end = sorted(np.random.choice(size, 2, replace=False))
    
    # Copy a segment from parent1
    child = [-1] * size
    child[start:end] = parent1[start:end]
    
    # Fill the remaining slots with elements from parent2 in order
    p2_pointer = 0
    for i in range(size):
        if child[i] == -1:
            while parent2[p2_pointer] in child:
                p2_pointer += 1
            child[i] = parent2[p2_pointer]
    return np.array(child)

def mutate(route, mutation_rate=0.1):
    """Randomly swaps two stops in the route to introduce spatial variations."""
    if np.random.rand() < mutation_rate:
        idx1, idx2 = np.random.choice(len(route), 2, replace=False)
        route[idx1], route[idx2] = route[idx2], route[idx1]
    return route

# --- 3. EXECUTION PIPELINE ---
def run_optimization(num_nodes=25, pop_size=100, generations=200, mutation_rate=0.15):
    print(f"Initializing Genetic Optimization for {num_nodes} delivery nodes...")
    coords = generate_delivery_nodes(num_nodes)
    dist_matrix = calculate_distance_matrix(coords)
    
    population = initialize_population(pop_size, num_nodes)
    best_distance = float('inf')
    best_route = None
    history = []

    for gen in range(generations):
        # Evaluate fitness (Total route distance)
        distances = [compute_route_distance(ind, dist_matrix) for ind in population]
        
        # Track the absolute best route in this generation
        min_dist_idx = np.argmin(distances)
        if distances[min_dist_idx] < best_distance:
            best_distance = distances[min_dist_idx]
            best_route = population[min_dist_idx]
            
        history.append(best_distance)
        
        # Log progress every 50 generations
        if gen % 50 == 0 or gen == generations - 1:
            print(f"Generation {gen:03d} -> Current Shortest Route Distance: {best_distance:.2f} km")
            
        # Selection & Breeding the next generation
        parents = select_parents(population, distances, pop_size)
        next_gen = []
        for i in range(0, pop_size, 2):
            p1, p2 = parents[i], parents[i+1]
            child1 = mutate(crossover(p1, p2), mutation_rate)
            child2 = mutate(crossover(p2, p1), mutation_rate)
            next_gen.extend([child1, child2])
            
        population = next_gen

    print("\nOptimization Complete!")
    full_best_path = [0] + list(best_route) + [0]
    print(f"Optimal Node Sequence: {full_best_path}")
    
    # --- 4. VISUALIZATION LAYER ---
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Optimization Progress Curve
    plt.subplot(1, 2, 1)
    plt.plot(history, color='#B9090B', linewidth=2)
    plt.title("Optimization Convergence Curve")
    plt.xlabel("Generations")
    plt.ylabel("Total Distance (km)")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Plot 2: Final Spatial Route Map
    plt.subplot(1, 2, 2)
    plt.scatter(coords[:, 0], coords[:, 1], color='blue', s=50, label='Delivery Stops', zorder=3)
    plt.scatter(coords[0, 0], coords[0, 1], color='red', s=150, marker='*', label='Depot (Warehouse)', zorder=4)
    
    # Draw path vectors
    for i in range(len(full_best_path) - 1):
        n1, n2 = full_best_path[i], full_best_path[i+1]
        plt.annotate('', xy=(coords[n2, 0], coords[n2, 1]), xytext=(coords[n1, 0], coords[n1, 1]),
                     arrowprops=dict(arrowstyle="->", color='black', lw=1.5, mutation_scale=15))
        
    plt.title(f"Final Optimized Logistics Map ({best_distance:.2f} km)")
    plt.xlabel("X Coordinate Space")
    plt.ylabel("Y Coordinate Space")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('optimized_route_output.png', dpi=300)
    print("Success! Route visualization saved as 'optimized_route_output.png'")
    plt.show()

if __name__ == "__main__":
    run_optimization()