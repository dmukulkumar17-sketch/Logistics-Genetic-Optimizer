# Algorithmic Logistics Optimization Engine: Genetic Algorithm Framework

A mathematical optimization framework designed to solve the NP-hard **Vehicle Routing Problem (VRP)** using a heuristic Genetic Algorithm approach. The system dynamically schedules distribution routing paths across multiple target nodes to drastically lower operational travel mileage.

## 🧬 Optimization Framework Blueprint
* **Chromosomal Representation:** Routes are modeled as permutation vectors of distinctive delivery node sequences.
* **Selection Strategy:** Tournament Selection ($k=3$) to preserve healthy evolutionary pressure while dodging premature convergence.
* **Crossover Mechanism:** Ordered Crossover (OX) to successfully pass down structural edge sequences from parent routes without triggering duplicate location faults.
* **Mutation Operator:** Swap Mutation applied at an adaptive rate to escape local minima bottlenecks.

## 📈 Convergence & Routing Metrics Visualization
The execution automatically evaluates performance criteria, plotting historical improvements alongside a spatial coordinate graph:

![Optimized Route Results](optimized_route_output.png)

## 🛠️ Technical Implementation Details
* **Language Core:** Python 3.10+
* **Vector Matrices & Math Calculations:** NumPy
* **Data Visualization Output Layer:** Matplotlib