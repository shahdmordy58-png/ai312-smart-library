import random
import matplotlib.pyplot as plt

# 1. Define the objective function
def fitness(x, y):
    return x**2 + y**2


# 2. Create the initial population
POPULATION_SIZE = 50
GENERATIONS = 100
MUTATION_RATE = 0.1

population = [
    [random.uniform(-10, 10), random.uniform(-10, 10)]
    for _ in range(POPULATION_SIZE)
]

best_history = []

# 3. Genetic Algorithm
for generation in range(GENERATIONS):

    # Evaluate fitness
    population.sort(key=lambda p: fitness(p[0], p[1]))

    best = population[0]
    best_history.append(fitness(best[0], best[1]))

    # Selection
    parents = population[:10]

    new_population = parents.copy()

    # Crossover and Mutation
    while len(new_population) < POPULATION_SIZE:
        parent1 = random.choice(parents)
        parent2 = random.choice(parents)

        child = [
            (parent1[0] + parent2[0]) / 2,
            (parent1[1] + parent2[1]) / 2
        ]

        # Mutation
        if random.random() < MUTATION_RATE:
            child[0] += random.uniform(-1, 1)

        if random.random() < MUTATION_RATE:
            child[1] += random.uniform(-1, 1)

        # Keep values within limits
        child[0] = max(-10, min(10, child[0]))
        child[1] = max(-10, min(10, child[1]))

        new_population.append(child)

    population = new_population

# 4. Final result
population.sort(key=lambda p: fitness(p[0], p[1]))
best_solution = population[0]

print("Best Solution:")
print("X =", best_solution[0])
print("Y =", best_solution[1])
print("Minimum Fitness =", fitness(best_solution[0], best_solution[1]))

# 5. Plot convergence
plt.plot(best_history)
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.title("Genetic Algorithm Optimization")
plt.grid()
plt.show()
