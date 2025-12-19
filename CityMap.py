import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import heapq
import random

# Define the city dictionaries
Phoenix_cities = {
    'Phoenix': {'Mesa': 17, 'Scottsdale': 12, 'Tempe': 9, 'Chandler': 24, 'Glendale': 10, 'Peoria': 20, 'Surprise': 25, 'Avondale': 15},
    'Mesa': {'Phoenix': 17, 'Tempe': 7, 'Chandler': 15, 'Glendale': 25},
    'Scottsdale': {'Phoenix': 12, 'Tempe': 10, 'Glendale': 15},
    'Tempe': {'Phoenix': 9, 'Mesa': 7, 'Chandler': 10, 'Scottsdale': 10},
    'Chandler': {'Phoenix': 24, 'Mesa': 15, 'Tempe': 10, 'Avondale': 18},
    'Glendale': {'Phoenix': 10, 'Scottsdale': 15, 'Peoria': 7, 'Mesa': 25},
    'Peoria': {'Phoenix': 20, 'Glendale': 7, 'Surprise': 10},
    'Surprise': {'Phoenix': 25, 'Peoria': 10, 'Avondale': 12},
    'Avondale': {'Phoenix': 15, 'Chandler': 18, 'Surprise': 12}
}

Phoenix_heuristics = {
    'Phoenix': 0,
    'Mesa': 17,
    'Scottsdale': 12,
    'Tempe': 9,
    'Chandler': 24,
    'Glendale': 10,
    'Peoria': 20,
    'Surprise': 25,
    'Avondale': 15
}

Los_Angeles_cities = {
    'Los Angeles': {'Burbank': 12,'Pasadena': 11,'Santa Monica': 15,'Long Beach': 22,},
    'Burbank': {'Los Angeles': 12,'Glendale': 5,},
    'Pasadena': {'Los Angeles': 11,'Glendale': 12, 'West Covina': 18,},
    'Santa Monica': {'Los Angeles': 15,'Inglewood': 25,},
    'Torrance': {'Long Beach': 14,'Inglewood': 30,},
    'Long Beach': {'Los Angeles': 22,'Torrance': 14, 'Norwalk': 25,},
    'Inglewood': {'Santa Monica': 25,'Torrance': 30,},
    'Glendale': {'Burbank': 5,'Pasadena': 12,},
    'West Covina': {'Pasadena': 18,},
    'Norwalk': {'Long Beach': 25,}
}

Los_Angeles_heuristics = {
    'Los Angeles': 0,                  
    'Burbank': 12,                     
    'Pasadena': 11,                    
    'Santa Monica': 15,                
    'Torrance': 20,                    
    'Long Beach': 25,                  
    'Inglewood': 30,                   
    'Glendale': 8,                     
    'West Covina': 35,                 
    'Norwalk': 40                      
}

Las_Vegas_cities = {
    'Las Vegas': {'Henderson': 16, 'North Las Vegas': 8, 'Spring Valley': 11, 'Paradise': 6, 'Sunrise Manor': 9, 'Enterprise': 14, 
                  'Boulder City': 32, 'Whitney': 12, 'Winchester': 6, 'Summerlin South': 14, 'Blue Diamond': 24, 'Nellis AFB': 18},
    'Henderson': {'Las Vegas': 16, 'Boulder City': 18, 'Whitney': 8, 'Paradise': 11},
    'North Las Vegas': {'Las Vegas': 8, 'Sunrise Manor': 10, 'Nellis AFB': 15},
    'Spring Valley': {'Las Vegas': 11, 'Paradise': 7, 'Enterprise': 10},
    'Paradise': {'Las Vegas': 6, 'Spring Valley': 7, 'Henderson': 11, 'Winchester': 5},
    'Sunrise Manor': {'Las Vegas': 9, 'North Las Vegas': 10, 'Nellis AFB': 8},
    'Enterprise': {'Las Vegas': 14, 'Spring Valley': 10, 'Blue Diamond': 12},
    'Boulder City': {'Las Vegas': 32, 'Henderson': 18},
    'Whitney': {'Las Vegas': 12, 'Henderson': 8},
    'Winchester': {'Las Vegas': 6, 'Paradise': 5},
    'Summerlin South': {'Las Vegas': 14},
    'Blue Diamond': {'Las Vegas': 24, 'Enterprise': 12},
    'Nellis AFB': {'Las Vegas': 18, 'North Las Vegas': 15, 'Sunrise Manor': 8}
}

Las_Vegas_heuristics = {
    'Las Vegas': 0,
    'Henderson': 16,
    'North Las Vegas': 8,
    'Spring Valley': 11,
    'Paradise': 6,
    'Sunrise Manor': 9,
    'Enterprise': 14,
    'Boulder City': 32,
    'Whitney': 12,
    'Winchester': 6,
    'Summerlin South': 14,
    'Blue Diamond': 24,
    'Nellis AFB': 18
}

San_Diego_cities = {
    'San Diego': { 'La Jolla': 20, 'Chula Vista': 10,},
    'La Jolla': {'San Diego': 20, 'Escondido': 25},
    'Chula Vista': {'San Diego': 10, 'Carlsbad': 15},
    'Carlsbad': {'Chula Vista': 15,},
    'Escondido': {'La Jolla': 25}
}

San_Diego_heuristics = {
    'San Diego': 0,                      
    'La Jolla': 15,                
    'Chula Vista': 10,      
    'Carlsbad': 12,               
    'Escondido': 9                   
}


def draw_city_graph_and_heuristics(city_dict, heuristics, title, path=None):
    G = nx.Graph()

    # build graph
    for city, neighbours in city_dict.items():
        for neighbour, distance in neighbours.items():
            G.add_edge(city, neighbour, weight=distance)

    fig = plt.figure(figsize=(8, 5))
    ax1 = plt.subplot2grid((1, 4), (0, 0), colspan=3)

    # layout (important: only compute once)
    pos = nx.spring_layout(G, seed=42)

    # draw full graph
    nx.draw(
        G,
        pos,
        with_labels=True,
        ax=ax1,
        node_size=1000,
        node_color="skyblue",
        edge_color="gray",
        font_size=10
    )

    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax1)

    # ---- highlight path (this is the only new bit) ----
    if path:
        path_edges = list(zip(path[:-1], path[1:]))

        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=path_edges,
            edge_color="red",
            width=3,
            ax=ax1
        )

        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=path,
            node_color="red",
            node_size=1500,
            ax=ax1
        )
    # --------------------------------------------------

    ax1.set_title(title)
    plt.show()





def uniform_cost_search(city, start_area, end_area):
    priority_frontier = [(0, start_area)]
    best_cost_to_area = {start_area: 0}
 
    
    cheapest_parent_chain = {start_area: None}

    while priority_frontier:
        current_cost, current_area = heapq.heappop(priority_frontier)

        # dont need this? 
        if current_cost != best_cost_to_area.get(current_area, float('inf')):
            continue
            
        # If this node is the goal
        if current_area == end_area:
            path = []
            while current_area is not None:
                path.append(current_area)
                current_area = cheapest_parent_chain[current_area]
            path.reverse()
            return current_cost, path

        # ELSE
        for neighbour, travel_cost_to_area in city[current_area].items():
            cost_to_neighbour = current_cost + travel_cost_to_area
            if cost_to_neighbour < best_cost_to_area.get(neighbour, float('inf')):
                best_cost_to_area[neighbour] = cost_to_neighbour
                cheapest_parent_chain[neighbour] = current_area
                heapq.heappush(priority_frontier, (cost_to_neighbour, neighbour))
    return float('inf'), []

def a_star_search(city, heuristics, start_area, end_area):
    
    # sorted by f(n) = g(n) + heuristic(n) | start area g(n) = 0. Also checking here for missing heursitic, not needed but nice
    priority_frontier = [(heuristics.get(start_area , 0), start_area)]
    
    # g (n) - actual best cost to area
    best_cost_to_area = {start_area: 0}
    cheapest_parent_chain = {start_area: None}

    while priority_frontier:
        current_priority, current_area = heapq.heappop(priority_frontier)

        expected_priority = best_cost_to_area.get(current_area, float('inf')) + heuristics.get(current_area, 0)

        if current_priority != expected_priority:
            continue

        if current_area == end_area:
            path = []
            while current_area is not None:
                path.append(current_area)
                current_area = cheapest_parent_chain[current_area]
            path.reverse()
            return best_cost_to_area[end_area], path

        
        for neighbour, travel_cost_to_area in city[current_area].items():
            cost_to_neighbour = best_cost_to_area[current_area] + travel_cost_to_area
            if cost_to_neighbour < best_cost_to_area.get(neighbour, float('inf')):
                best_cost_to_area[neighbour] = cost_to_neighbour
                cheapest_parent_chain[neighbour] = current_area
                neighbour_priority = cost_to_neighbour+heuristics[neighbour]
                heapq.heappush(priority_frontier, (neighbour_priority, neighbour))
    return float('inf'), []

def init_population(cities, pop_size=2):
    population = []
    for _ in range(pop_size):
        individual = random.sample(cities, len(cities))
        population.append(individual)
    return population

def calculate_fitness(route, distance_matrix):
    route = ["Phoenix"] + route + ["Phoenix"]
    total = 0
    for i in range(len(route) - 1):
        a = route[i]
        b = route[i + 1]
        total += distance_matrix[a][b]
    return total 


def select_parents(population, dist):
    costs = []
    # Step 1: compute route cost for every chromosome
    for chromosome in population:
        cost = calculate_fitness(chromosome, dist)
        costs.append(cost)

    weights = []

    # Step 2: convert costs to selection weights
    for cost in costs:
        weight = 1 / (cost + 0.000000001)
        weights.append(weight)

    # Step 3: pick two parents using the weights
    parents = random.choices(population, weights=weights, k=2)

    return parents

def crossover(parent_a, parent_b):
    size_of_chromosome = len(parent_a)
    parent_a_start_cut, parent_a_end_cut = sorted(random.sample(range(size_of_chromosome), 2))
    # Empty list (-1 placeholders) with size slots
    child = [-1] * size_of_chromosome

    child[parent_a_start_cut:parent_a_end_cut] = parent_a[parent_a_start_cut:parent_a_end_cut]

    current_pos = 0

    for city in parent_b:
        if city not in child:
            while child[current_pos] != -1:
                current_pos+=1
            child[current_pos] = city
            
    return child

def perform_mutation(chromosome, mutation_multiplyer):
    if random.random() < mutation_multiplyer:
        candidate_a, candidate_b = random.sample(range(len(chromosome)), 2)
        chromosome[candidate_a], chromosome[candidate_b] = chromosome[candidate_b], chromosome[candidate_a]

def genetic_algorithim(cities):
    office_dist = {
        "Phoenix": {"Phoenix": 0, "Los Angeles": 370, "San Diego": 355, "Las Vegas": 300},
        "Los Angeles": {"Phoenix": 370, "Los Angeles": 0, "San Diego": 120, "Las Vegas": 270},
        "San Diego": {"Phoenix": 355, "Los Angeles": 120, "San Diego": 0, "Las Vegas": 330},
        "Las Vegas": {"Phoenix": 300, "Los Angeles": 270, "San Diego": 330, "Las Vegas": 0}
    }

    if len(cities) == 0:
        return [], 0, 0  # route, cost, generation_found

    if len(cities) == 1:
        only = cities[0]
        # Phoenix -> only -> Phoenix
        cost = office_dist["Phoenix"][only] + office_dist[only]["Phoenix"]
        return [only], cost, 0
    #cities = ["Los Angeles", "San Diego", "Las Vegas"]
    population = init_population(cities)
    generations = 20
    population_size = len(population)
    mutation_rate = 0.2

    best_individual = None
    best_distance = float("inf")
    best_gen = None

    for gen in range(generations):

        # 1) Breed a full next population
        next_population = []

        for _ in range(population_size // 2):
            parents = select_parents(population, office_dist)  
            parent1 = parents[0]
            parent2 = parents[1]

            child1 = crossover(parent1, parent2)
            child2 = crossover(parent2, parent1)

            perform_mutation(child1, mutation_rate)
            perform_mutation(child2, mutation_rate)

            next_population.append(child1)
            next_population.append(child2)

        # 2) Elitism / survivor selection 
        population = sorted(
            next_population,
            key=lambda x: calculate_fitness(x, office_dist)
        )[:population_size]

        # 3) Track best so far (once per generation)
        current_best_individual = population[0]
        current_best_distance = calculate_fitness(current_best_individual, office_dist)

        if current_best_distance < best_distance:
            best_individual = current_best_individual
            best_distance = current_best_distance
            best_gen = gen

            

    # return AFTER all generations
    return best_individual, best_distance, best_gen


def draw_route_graph(route):
    office_dist = {
        "Phoenix": {"Phoenix": 0, "Los Angeles": 370, "San Diego": 355, "Las Vegas": 300},
        "Los Angeles": {"Phoenix": 370, "Los Angeles": 0, "San Diego": 120, "Las Vegas": 270},
        "San Diego": {"Phoenix": 355, "Los Angeles": 120, "San Diego": 0, "Las Vegas": 330},
        "Las Vegas": {"Phoenix": 300, "Los Angeles": 270, "San Diego": 330, "Las Vegas": 0}
    }

    # Full route including start/end
    full_route = ["Phoenix"] + route + ["Phoenix"]

    G = nx.Graph()

    # Add only edges that are actually travelled
    for i in range(len(full_route) - 1):
        a = full_route[i]
        b = full_route[i + 1]
        G.add_edge(a, b, weight=office_dist[a][b])

    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(7, 6))
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=2500,
        node_color="lightblue",
        font_size=10,
        edge_color="black"
    )

    edge_labels = nx.get_edge_attributes(G, "weight")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.title("Optimised Route (Genetic Algorithm)")
    plt.show()




    