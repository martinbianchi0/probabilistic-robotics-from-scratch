import argparse
import csv
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


OCCUPIED_THRESHOLD = 0.4
OCCUPANCY_WEIGHT = 1.0
PLOT_PAUSES = True


# =============================================================================
# FUNCIONES AUXILIARES GENERALES
# =============================================================================

def set_plot_pauses(enabled):
    global PLOT_PAUSES
    PLOT_PAUSES = enabled


def maybe_pause(seconds=1e-5):
    if PLOT_PAUSES:
        plt.pause(seconds)


def as_int_cell(cell):
    return np.asarray(cell, dtype=np.int32)


def as_float_point(point):
    return np.asarray(point, dtype=float)


def in_bounds(cell, occ_map):
    y, x = int(cell[0]), int(cell[1])
    return 0 <= y < occ_map.shape[0] and 0 <= x < occ_map.shape[1]


def is_occupied(cell, occ_map, threshold=OCCUPIED_THRESHOLD):
    if not in_bounds(cell, occ_map):
        return True
    y, x = int(cell[0]), int(cell[1])
    return occ_map[y, x] >= threshold


def point_is_free(point, occ_map):
    cell = np.rint(point).astype(int)
    return not is_occupied(cell, occ_map)


def bresenham_cells(p1, p2):
    y1, x1 = int(round(p1[0])), int(round(p1[1]))
    y2, x2 = int(round(p2[0])), int(round(p2[1]))

    dy = abs(y2 - y1)
    dx = abs(x2 - x1)
    sy = 1 if y1 < y2 else -1
    sx = 1 if x1 < x2 else -1
    err = dx - dy

    cells = []
    while True:
        cells.append(np.array([y1, x1], dtype=np.int32))
        if y1 == y2 and x1 == x2:
            break

        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy

    return cells


def line_cost(p1, p2, occ_map):
    cells = bresenham_cells(p1, p2)
    if any(is_occupied(cell, occ_map) for cell in cells):
        return np.inf

    distance = np.linalg.norm(as_float_point(p2) - as_float_point(p1))
    occupancies = [occ_map[int(cell[0]), int(cell[1])] for cell in cells]
    return distance * (1.0 + OCCUPANCY_WEIGHT * float(np.mean(occupancies)))


def reconstruct_path(predecessors, start, goal):
    start = as_int_cell(start)
    current = as_int_cell(goal)
    path = [current.copy()]
    max_steps = predecessors.shape[0] * predecessors.shape[1] + 1

    for _ in range(max_steps):
        if np.array_equal(current, start):
            path.reverse()
            return path

        predecessor = predecessors[current[0], current[1]]
        if predecessor[0] < 0:
            return []
        if np.array_equal(predecessor, current):
            path.reverse()
            return path

        current = predecessor.copy()
        path.append(current.copy())

    return []


def path_length(path):
    if len(path) < 2:
        return 0.0
    return float(sum(np.linalg.norm(as_float_point(b) - as_float_point(a))
                     for a, b in zip(path[:-1], path[1:])))


def path_collision_free(path, occ_map):
    if not path:
        return False
    return all(bresenham_line_of_sight(a, b, occ_map) for a, b in zip(path[:-1], path[1:]))


def nearest_node(nodes, q_rand):
    nodes_array = np.asarray(nodes)
    distances = np.linalg.norm(nodes_array - q_rand, axis=1)
    idx_nearest = int(np.argmin(distances))
    return idx_nearest, nodes[idx_nearest]


def steer(q_near, q_rand, step_size):
    direction = q_rand - q_near
    distance = np.linalg.norm(direction)
    if distance == 0:
        return q_near.copy()
    return q_near + direction / distance * min(step_size, distance)


def sample_free_point(occ_map, goal, goal_bias=0.1, max_tries=100):
    if random.random() < goal_bias:
        return np.array(goal, dtype=float)

    for _ in range(max_tries):
        q_rand = np.array([
            random.uniform(0, occ_map.shape[0] - 1),
            random.uniform(0, occ_map.shape[1] - 1),
        ])
        if point_is_free(q_rand, occ_map):
            return q_rand

    return np.array([
        random.uniform(0, occ_map.shape[0] - 1),
        random.uniform(0, occ_map.shape[1] - 1),
    ])


def reconstruct_tree_path(nodes, parents, goal_idx):
    path = []
    curr_idx = goal_idx
    safety = len(nodes) + 1

    while curr_idx is not None and safety > 0:
        path.append(nodes[curr_idx].copy())
        curr_idx = parents[curr_idx]
        safety -= 1

    path.reverse()
    return path


def is_ancestor(possible_ancestor, idx, parents):
    curr = parents[idx]
    while curr is not None:
        if curr == possible_ancestor:
            return True
        curr = parents[curr]
    return False


def propagate_subtree_costs(root_idx, nodes, parents, costs):
    for child_idx, parent_idx in list(parents.items()):
        if parent_idx == root_idx:
            costs[child_idx] = costs[root_idx] + np.linalg.norm(nodes[child_idx] - nodes[root_idx])
            propagate_subtree_costs(child_idx, nodes, parents, costs)


def draw_tree(nodes, parents):
    for idx, parent_idx in parents.items():
        if parent_idx is not None:
            p = nodes[idx]
            p_parent = nodes[parent_idx]
            plt.plot([p[0], p_parent[0]], [p[1], p_parent[1]], 'y-', alpha=0.35)


def draw_line_path(path, color='b-', linewidth=2.5):
    for a, b in zip(path[:-1], path[1:]):
        plt.plot([a[0], b[0]], [a[1], b[1]], color, linewidth=linewidth, zorder=5)


def save_and_maybe_show(output_path=None, show=True):
    plt.legend(loc='upper right')
    plt.tight_layout()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, format='jpg', dpi=160, pil_kwargs={'quality': 95})
        print("Figura guardada: " + str(output_path))

    if show:
        print("\n[INFO] Mostrando mapa final. Cierre la ventana grafica para terminar.")
        plt.show()
    else:
        plt.close()


def metric_row(algorithm, found, path, extra=None):
    extra = extra or {}
    row = {
        'algorithm': algorithm,
        'found': bool(found),
        'path_length': path_length(path) if path else np.inf,
    }
    row.update(extra)
    return row


# =============================================================================
# 1. SECCION: CAMPOS POTENCIALES ARTIFICIALES (APF)
# =============================================================================

def get_attractive_force(cell, goal, k_att=1.0):
    # Fuerza lineal hacia la meta: apunta desde la celda actual al objetivo.
    cell = as_float_point(cell)
    goal = as_float_point(goal)
    return k_att * (goal - cell)


def get_repulsive_force(cell, occ_map, k_rep=100.0, d_0=5.0):
    # Fuerza repulsiva solo dentro de la distancia de influencia d_0.
    cell = as_float_point(cell)
    f_rep = np.zeros(2)

    min_y = max(0, int(np.floor(cell[0] - d_0)))
    max_y = min(occ_map.shape[0] - 1, int(np.ceil(cell[0] + d_0)))
    min_x = max(0, int(np.floor(cell[1] - d_0)))
    max_x = min(occ_map.shape[1] - 1, int(np.ceil(cell[1] + d_0)))

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            if occ_map[y, x] < OCCUPIED_THRESHOLD:
                continue

            obstacle = np.array([y, x], dtype=float)
            direction = cell - obstacle
            distance = np.linalg.norm(direction)
            if distance <= 1e-6 or distance >= d_0:
                continue

            magnitude = k_rep * (1.0 / distance - 1.0 / d_0) / (distance ** 2)
            f_rep += magnitude * direction / distance

    return f_rep


def run_potential_fields(occ_map, start, goal, max_steps=500, step_size=0.5,
                         show=True, output_path=None):
    print("Ejecutando Campos Potenciales Artificiales...")
    plot_map(occ_map, start, goal)
    current = np.array(start, dtype=float)
    path = [np.copy(current)]
    found_goal = False
    stopped_by_minimum = False

    for _ in range(max_steps):
        if np.linalg.norm(current - goal) < 1.0:
            print("Campos Potenciales: Meta alcanzada.")
            found_goal = True
            break

        f_att = get_attractive_force(current, goal)
        f_rep = get_repulsive_force(current, occ_map)
        f_total = f_att + f_rep
        norm = np.linalg.norm(f_total)

        if norm <= 0.01:
            stopped_by_minimum = True
            print("Campos Potenciales: fuerza casi nula, posible minimo local.")
            break

        candidate = current + (f_total / norm) * step_size
        if not point_is_free(candidate, occ_map):
            stopped_by_minimum = True
            print("Campos Potenciales: proximo paso en obstaculo, se detiene.")
            break

        current = candidate
        path.append(np.copy(current))
        plt.plot(current[0], current[1], 'bo', markersize=2)
        maybe_pause(0.001)

        if len(path) >= 25 and np.linalg.norm(path[-1] - path[-25]) < 1.0:
            stopped_by_minimum = True
            print("Campos Potenciales: estancado, posible minimo local.")
            break

    if path:
        draw_line_path(path, color='b-', linewidth=1.5)

    real_length = path_length(path)
    print("Pasos generados  : " + str(len(path)))
    print("Longitud real    : " + str(real_length))
    print("Minimo local     : " + str(stopped_by_minimum))

    save_and_maybe_show(output_path, show)
    return metric_row('apf', found_goal, path, {
        'steps': len(path),
        'local_minimum': stopped_by_minimum,
    })


# =============================================================================
# 2. FUNCIONES AUXILIARES Y DE INFRAESTRUCTURA (A* / DIJKSTRA)
# =============================================================================

def get_neighborhood(cell, occ_map_shape):
    # Vecinos con 8-conectividad dentro de los limites del mapa.
    cell = as_int_cell(cell)
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue

            neighbor = np.array([cell[0] + dy, cell[1] + dx], dtype=np.int32)
            if 0 <= neighbor[0] < occ_map_shape[0] and 0 <= neighbor[1] < occ_map_shape[1]:
                neighbors.append(neighbor)

    return neighbors


def get_edge_cost(parent, child, occ_map):
    parent = as_int_cell(parent)
    child = as_int_cell(child)
    delta = child - parent

    if np.array_equal(parent, child):
        return 0.0
    if np.max(np.abs(delta)) > 1:
        return np.inf
    if is_occupied(parent, occ_map) or is_occupied(child, occ_map):
        return np.inf

    # Evita cortar esquinas pasando en diagonal entre dos obstaculos.
    if abs(delta[0]) == 1 and abs(delta[1]) == 1:
        side_a = np.array([parent[0], child[1]], dtype=np.int32)
        side_b = np.array([child[0], parent[1]], dtype=np.int32)
        if is_occupied(side_a, occ_map) or is_occupied(side_b, occ_map):
            return np.inf

    distance = np.linalg.norm(delta)
    occ_penalty = 0.5 * (occ_map[parent[0], parent[1]] + occ_map[child[0], child[1]])
    return float(distance * (1.0 + OCCUPANCY_WEIGHT * occ_penalty))


def update_grid_neighbor(parent, neighbor, costs, predecessors, closed_flags, occ_map):
    if closed_flags[neighbor[0], neighbor[1]] == 1:
        return

    edge_cost = get_edge_cost(parent, neighbor, occ_map)
    if not np.isfinite(edge_cost):
        return

    new_cost = costs[parent[0], parent[1]] + edge_cost
    if new_cost < costs[neighbor[0], neighbor[1]]:
        costs[neighbor[0], neighbor[1]] = new_cost
        predecessors[neighbor[0], neighbor[1]] = parent


def run_dijkstra(occ_map, start, goal, show=True, output_path=None):
    """
    Calcula el camino de costo minimo usando Dijkstra.
    """
    print("Ejecutando Algoritmo de Dijkstra...")
    plot_map(occ_map, start, goal)

    costs = np.ones(occ_map.shape) * np.inf
    closed_flags = np.zeros(occ_map.shape)
    predecessors = -np.ones(occ_map.shape + (2,), dtype=np.int32)

    costs[start[0], start[1]] = 0
    parent = as_int_cell(start)
    skipper = 0

    while not np.array_equal(parent, goal):
        open_costs = np.where(closed_flags == 1, np.inf, costs)
        x, y = np.unravel_index(open_costs.argmin(), open_costs.shape)

        if open_costs[x, y] == np.inf:
            break

        parent = np.array([x, y], dtype=np.int32)
        closed_flags[x, y] = 1

        for neighbor in get_neighborhood(parent, occ_map.shape):
            update_grid_neighbor(parent, neighbor, costs, predecessors, closed_flags, occ_map)

        skipper += 1
        plot_expanded(parent, start, goal, wait=(skipper % 15 == 0))

    if np.array_equal(parent, goal):
        return reconstruct_and_plot_path('dijkstra', predecessors, costs, start, goal, occ_map,
                                         closed_flags, show, output_path)

    print("No se encontro un camino valido.")
    save_and_maybe_show(output_path, show)
    return metric_row('dijkstra', False, [], {'expanded': int(np.count_nonzero(closed_flags))})


def get_heuristic(cell, goal):
    # Distancia euclidiana: admisible y consistente si no se pondera por encima de 1.
    return float(np.linalg.norm(as_float_point(goal) - as_float_point(cell)))


def run_astar(occ_map, start, goal, heuristic_weight=1.0, show=True, output_path=None):
    """
    Calcula el camino de costo minimo utilizando A*.
    """
    print("Ejecutando Algoritmo A* (peso h = " + str(heuristic_weight) + ")...")
    plot_map(occ_map, start, goal)

    costs = np.ones(occ_map.shape) * np.inf
    closed_flags = np.zeros(occ_map.shape)
    predecessors = -np.ones(occ_map.shape + (2,), dtype=np.int32)

    heuristic = np.zeros(occ_map.shape)
    for x in range(occ_map.shape[0]):
        for y in range(occ_map.shape[1]):
            heuristic[x, y] = heuristic_weight * get_heuristic([x, y], goal)

    costs[start[0], start[1]] = 0
    parent = as_int_cell(start)
    skipper = 0

    while not np.array_equal(parent, goal):
        open_costs = np.where(closed_flags == 1, np.inf, costs) + heuristic
        x, y = np.unravel_index(open_costs.argmin(), open_costs.shape)

        if open_costs[x, y] == np.inf:
            break

        parent = np.array([x, y], dtype=np.int32)
        closed_flags[x, y] = 1

        for neighbor in get_neighborhood(parent, occ_map.shape):
            update_grid_neighbor(parent, neighbor, costs, predecessors, closed_flags, occ_map)

        skipper += 1
        plot_expanded(parent, start, goal, wait=(skipper % 5 == 0))

    algorithm = 'astar_w' + weight_label(heuristic_weight)
    if np.array_equal(parent, goal):
        return reconstruct_and_plot_path(algorithm, predecessors, costs, start, goal, occ_map,
                                         closed_flags, show, output_path)

    print("No se encontro un camino valido.")
    save_and_maybe_show(output_path, show)
    return metric_row(algorithm, False, [], {'expanded': int(np.count_nonzero(closed_flags))})


def reconstruct_and_plot_path(algorithm, predecessors, costs, start, goal, occ_map, closed_flags,
                              show=True, output_path=None):
    path = reconstruct_path(predecessors, start, goal)
    if not path:
        print("No se pudo reconstruir el camino.")
        save_and_maybe_show(output_path, show)
        return metric_row(algorithm, False, [], {'expanded': int(np.count_nonzero(closed_flags))})

    for point in path:
        plot_path(point, goal, wait=False)
    draw_line_path(path, color='b-', linewidth=1.8)

    real_length = path_length(path)
    expanded = int(np.count_nonzero(closed_flags))
    print("Meta alcanzada  : " + str(goal))
    print("Celdas expandidas: " + str(expanded))
    print("Costo del camino : " + str(costs[goal[0], goal[1]]))
    print("Longitud real    : " + str(real_length))
    print("Camino sin colision: " + str(path_collision_free(path, occ_map)))

    save_and_maybe_show(output_path, show)
    return metric_row(algorithm, True, path, {
        'expanded': expanded,
        'cost': float(costs[goal[0], goal[1]]),
        'points': len(path),
    })


# =============================================================================
# 4. THETA* (A* CON SALTO DE ANGULO)
# =============================================================================

def bresenham_line_of_sight(p1, p2, occ_map):
    """
    Determina si hay linea de vision directa entre p1 y p2 usando Bresenham.
    """
    return all(not is_occupied(cell, occ_map) for cell in bresenham_cells(p1, p2))


def run_thetastar(occ_map, start, goal, show=True, output_path=None):
    print("Ejecutando Theta* (Any-Angle Path Planning)...")
    plot_map(occ_map, start, goal)

    costs = np.ones(occ_map.shape) * np.inf
    closed_flags = np.zeros(occ_map.shape)
    predecessors = -np.ones(occ_map.shape + (2,), dtype=np.int32)

    heuristic = np.zeros(occ_map.shape)
    for x in range(occ_map.shape[0]):
        for y in range(occ_map.shape[1]):
            heuristic[x, y] = get_heuristic([x, y], goal)

    costs[start[0], start[1]] = 0
    predecessors[start[0], start[1]] = start

    parent = as_int_cell(start)
    skipper = 0

    while not np.array_equal(parent, goal):
        open_costs = np.where(closed_flags == 1, np.inf, costs) + heuristic
        x, y = np.unravel_index(open_costs.argmin(), open_costs.shape)
        if open_costs[x, y] == np.inf:
            break

        parent = np.array([x, y], dtype=np.int32)
        closed_flags[x, y] = 1

        skipper += 1
        plot_expanded(parent, start, goal, wait=(skipper % 10 == 0))

        for neighbor in get_neighborhood(parent, occ_map.shape):
            if closed_flags[neighbor[0], neighbor[1]] == 1:
                continue

            predecessor = predecessors[parent[0], parent[1]]
            if predecessor[0] >= 0 and bresenham_line_of_sight(predecessor, neighbor, occ_map):
                candidate_cost = costs[predecessor[0], predecessor[1]] + line_cost(predecessor, neighbor, occ_map)
                candidate_parent = predecessor
            else:
                edge_cost = get_edge_cost(parent, neighbor, occ_map)
                candidate_cost = costs[parent[0], parent[1]] + edge_cost
                candidate_parent = parent

            if candidate_cost < costs[neighbor[0], neighbor[1]]:
                costs[neighbor[0], neighbor[1]] = candidate_cost
                predecessors[neighbor[0], neighbor[1]] = candidate_parent

    algorithm = 'theta_star'
    if np.array_equal(parent, goal):
        path = reconstruct_path(predecessors, start, goal)
        draw_line_path(path)

        real_length = path_length(path)
        expanded = int(np.count_nonzero(closed_flags))
        print("Theta*: Camino encontrado.")
        print("Celdas expandidas: " + str(expanded))
        print("Costo del camino : " + str(costs[goal[0], goal[1]]))
        print("Longitud real    : " + str(real_length))

        save_and_maybe_show(output_path, show)
        return metric_row(algorithm, True, path, {
            'expanded': expanded,
            'cost': float(costs[goal[0], goal[1]]),
            'points': len(path),
        })

    print("No se encontro un camino valido con Theta*.")
    save_and_maybe_show(output_path, show)
    return metric_row(algorithm, False, [], {'expanded': int(np.count_nonzero(closed_flags))})


# =============================================================================
# 5. SECCION: RRT (RAPIDLY-EXPLORING RANDOM TREES)
# =============================================================================

def is_collision_free(p1, p2, occ_map):
    # Para RRT/RRT* alcanza con chequear las celdas atravesadas por la arista.
    # Bresenham evita muestrear decenas de puntos flotantes por cada candidato.
    p1 = as_float_point(p1)
    p2 = as_float_point(p2)
    if not point_is_free(p1, occ_map) or not point_is_free(p2, occ_map):
        return False

    cell_1 = np.rint(p1).astype(np.int32)
    cell_2 = np.rint(p2).astype(np.int32)
    return bresenham_line_of_sight(cell_1, cell_2, occ_map)


def run_rrt(occ_map, start, goal, max_nodes=10000, step_size=2.0,
            show=True, output_path=None, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    print("Ejecutando RRT...")
    plot_map(occ_map, start, goal)
    nodes = [np.array(start, dtype=float)]
    parents = {0: None}

    found_goal = False
    goal_idx = None
    for i in range(max_nodes):
        q_rand = sample_free_point(occ_map, goal)

        idx_nearest, q_near = nearest_node(nodes, q_rand)
        q_new = steer(q_near, q_rand, step_size)

        if np.linalg.norm(q_new - q_near) <= 1e-9:
            continue

        if is_collision_free(q_near, q_new, occ_map):
            nodes.append(q_new)
            new_idx = len(nodes) - 1
            parents[new_idx] = idx_nearest

            if show:
                plt.plot([q_near[0], q_new[0]], [q_near[1], q_new[1]], 'y-', alpha=0.45)
            if show and i % 10 == 0:
                maybe_pause()

            if np.linalg.norm(q_new - goal) < step_size and is_collision_free(q_new, goal, occ_map):
                nodes.append(np.array(goal, dtype=float))
                goal_idx = len(nodes) - 1
                parents[goal_idx] = new_idx
                found_goal = True
                break

    path = []
    if not found_goal:
        print("RRT: No se encontro un camino valido.")
    else:
        print("RRT: Camino encontrado.")
        path = reconstruct_tree_path(nodes, parents, goal_idx)
        if not show:
            draw_tree(nodes, parents)
        draw_line_path(path)
        print("Nodos totales generados : " + str(len(nodes)))
        print("Longitud real del camino: " + str(path_length(path)))

    save_and_maybe_show(output_path, show)
    return metric_row('rrt', found_goal, path, {
        'nodes': len(nodes),
        'seed': seed if seed is not None else '',
    })


def run_rrt_star(occ_map, start, goal, max_nodes=2500, step_size=3.0,
                 search_radius=6.0, show=True, output_path=None, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    print("Ejecutando RRT* (Optimal Path Planning)...")
    plot_map(occ_map, start, goal)

    nodes = [np.array(start, dtype=float)]
    parents = {0: None}
    costs = {0: 0.0}

    found_goal = False
    goal_idx = None
    min_goal_cost = np.inf

    for i in range(max_nodes):
        q_rand = sample_free_point(occ_map, goal)

        idx_nearest, q_near = nearest_node(nodes, q_rand)
        q_new = steer(q_near, q_rand, step_size)

        if np.linalg.norm(q_new - q_near) <= 1e-9:
            continue
        if not is_collision_free(q_near, q_new, occ_map):
            continue

        nodes_array = np.asarray(nodes)
        distances = np.linalg.norm(nodes_array - q_new, axis=1)
        candidate_indices = np.flatnonzero(distances <= search_radius)
        near_indices = [
            int(idx) for idx in candidate_indices
            if is_collision_free(nodes[idx], q_new, occ_map)
        ]

        idx_best = idx_nearest
        cost_best = costs[idx_nearest] + np.linalg.norm(q_new - q_near)
        for idx_near in near_indices:
            candidate_cost = costs[idx_near] + np.linalg.norm(q_new - nodes[idx_near])
            if candidate_cost < cost_best:
                idx_best = idx_near
                cost_best = candidate_cost

        nodes.append(q_new)
        new_idx = len(nodes) - 1
        parents[new_idx] = idx_best
        costs[new_idx] = cost_best

        for idx_near in near_indices:
            if idx_near == 0 or idx_near == idx_best or is_ancestor(idx_near, new_idx, parents):
                continue

            new_cost = costs[new_idx] + np.linalg.norm(nodes[idx_near] - q_new)
            if new_cost < costs[idx_near] and is_collision_free(q_new, nodes[idx_near], occ_map):
                parents[idx_near] = new_idx
                costs[idx_near] = new_cost
                propagate_subtree_costs(idx_near, nodes, parents, costs)

        if np.linalg.norm(q_new - goal) < step_size and is_collision_free(q_new, goal, occ_map):
            cost_to_goal = costs[new_idx] + np.linalg.norm(q_new - goal)
            if cost_to_goal < min_goal_cost:
                min_goal_cost = cost_to_goal
                if goal_idx is not None:
                    parents[goal_idx] = new_idx
                    costs[goal_idx] = min_goal_cost
                else:
                    nodes.append(np.array(goal, dtype=float))
                    goal_idx = len(nodes) - 1
                    parents[goal_idx] = new_idx
                    costs[goal_idx] = min_goal_cost
                found_goal = True

        if i % 250 == 0:
            maybe_pause()

    plt.clf()
    plot_map(occ_map, start, goal)
    draw_tree(nodes, parents)

    path = []
    if found_goal:
        print("RRT*: Mejor camino encontrado.")
        path = reconstruct_tree_path(nodes, parents, goal_idx)
        draw_line_path(path)
        print("Nodos totales generados : " + str(len(nodes)))
        print("Costo acumulado a meta  : " + str(costs[goal_idx]))
        print("Longitud real del camino: " + str(path_length(path)))
    else:
        print("RRT*: No se encontro un camino valido.")

    save_and_maybe_show(output_path, show)
    return metric_row('rrt_star', found_goal, path, {
        'nodes': len(nodes),
        'cost': float(costs[goal_idx]) if found_goal else np.inf,
        'seed': seed if seed is not None else '',
    })


# =============================================================================
# FUNCIONES PRINCIPALES Y DE VISUALIZACION ORIGINALES
# =============================================================================

def plot_map(occ_map, start, goal):
    if not plt.get_fignums():
        plt.figure(figsize=(8, 7))
    plt.clf()
    plt.imshow(occ_map.T, cmap=plt.cm.gray, interpolation='none', origin='upper')
    plt.plot([start[0]], [start[1]], 'ro', label='Inicio')
    plt.plot([goal[0]], [goal[1]], 'go', label='Meta')
    plt.axis([0, occ_map.shape[0] - 1, 0, occ_map.shape[1] - 1])
    plt.xlabel('x')
    plt.ylabel('y')


def plot_expanded(expanded, start, goal, wait=True):
    if np.array_equal(expanded, start) or np.array_equal(expanded, goal):
        return
    plt.plot([expanded[0]], [expanded[1]], 'yo', markersize=3)
    if wait:
        maybe_pause()


def plot_path(path, goal, wait=True, predecessor=None):
    if np.array_equal(path, goal):
        return

    if predecessor is not None:
        plt.plot([predecessor[0], path[0]], [predecessor[1], path[1]],
                 'b-', linewidth=2, zorder=5)
    else:
        plt.plot([path[0]], [path[1]], 'bo', markersize=4, zorder=5)

    if wait:
        maybe_pause()


def load_map():
    map_path = Path(__file__).resolve().parent / 'map.txt'
    occ_map = np.loadtxt(map_path)
    return np.kron(occ_map, np.ones((2, 2)))


def output_file(results_dir, filename):
    return Path(results_dir) / filename


def weight_label(weight):
    weight = float(weight)
    if weight.is_integer():
        return str(int(weight))
    return str(weight).replace('.', '_')


def run_selected_algorithm(args, occ_map, start, goal):
    results_dir = Path(args.results_dir)
    show = not args.no_show
    set_plot_pauses(show)

    if args.algorithm == 'apf':
        return [run_potential_fields(occ_map, start, goal, show=show,
                                     output_path=output_file(results_dir, 'apf.jpg'))]
    if args.algorithm == 'dijkstra':
        return [run_dijkstra(occ_map, start, goal, show=show,
                             output_path=output_file(results_dir, 'dijkstra.jpg'))]
    if args.algorithm == 'astar':
        label = weight_label(args.heuristic_weight)
        return [run_astar(occ_map, start, goal, heuristic_weight=args.heuristic_weight,
                          show=show, output_path=output_file(results_dir, 'astar_w' + label + '.jpg'))]
    if args.algorithm == 'thetastar':
        return [run_thetastar(occ_map, start, goal, show=show,
                              output_path=output_file(results_dir, 'theta_star.jpg'))]
    if args.algorithm == 'rrt':
        return [run_rrt(occ_map, start, goal, show=show, seed=args.seed,
                        output_path=output_file(results_dir, 'rrt_seed_' + str(args.seed) + '.jpg'))]
    if args.algorithm == 'rrtstar':
        return [run_rrt_star(occ_map, start, goal, max_nodes=args.rrtstar_nodes,
                             show=show, seed=args.seed,
                             output_path=output_file(results_dir, 'rrt_star_seed_' + str(args.seed) + '.jpg'))]

    metrics = []
    metrics.append(run_potential_fields(occ_map, start, goal, show=show,
                                        output_path=output_file(results_dir, 'apf.jpg')))
    metrics.append(run_dijkstra(occ_map, start, goal, show=show,
                                output_path=output_file(results_dir, 'dijkstra.jpg')))
    for weight in (1, 2, 5, 10):
        metrics.append(run_astar(occ_map, start, goal, heuristic_weight=weight, show=show,
                                 output_path=output_file(results_dir, 'astar_w' + str(weight) + '.jpg')))
    metrics.append(run_thetastar(occ_map, start, goal, show=show,
                                 output_path=output_file(results_dir, 'theta_star.jpg')))
    for seed in (0, 1, 2):
        metrics.append(run_rrt(occ_map, start, goal, show=show, seed=seed,
                               output_path=output_file(results_dir, 'rrt_seed_' + str(seed) + '.jpg')))
    metrics.append(run_rrt_star(occ_map, start, goal, max_nodes=args.rrtstar_nodes,
                                show=show, seed=0,
                                output_path=output_file(results_dir, 'rrt_star_seed_0.jpg')))
    return metrics


def write_metrics(metrics, results_dir):
    if not metrics:
        return

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    def clean(value):
        if value is None or value == '':
            return 'n/a'
        if isinstance(value, float) and not np.isfinite(value):
            return 'n/a'
        return value

    def normalized(row):
        work_type = 'n/a'
        work_count = 'n/a'
        notes = []

        if 'steps' in row:
            work_type = 'steps'
            work_count = row['steps']
        elif 'expanded' in row:
            work_type = 'expanded'
            work_count = row['expanded']
        elif 'nodes' in row:
            work_type = 'nodes'
            work_count = row['nodes']

        if 'points' in row:
            notes.append('points=' + str(row['points']))
        if 'local_minimum' in row:
            notes.append('local_minimum=' + str(row['local_minimum']))

        return {
            'algorithm': row['algorithm'],
            'found': row['found'],
            'path_length': clean(row.get('path_length')),
            'work_type': work_type,
            'work_count': clean(work_count),
            'cost': clean(row.get('cost')),
            'seed': clean(row.get('seed')),
            'notes': '; '.join(notes) if notes else 'n/a',
        }

    csv_path = results_dir / 'metricas.csv'
    with csv_path.open('w', newline='') as csvfile:
        fieldnames = ['algorithm', 'found', 'path_length', 'work_type',
                      'work_count', 'cost', 'seed', 'notes']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics:
            writer.writerow(normalized(row))
    print("Metricas guardadas: " + str(csv_path))


def parse_args():
    parser = argparse.ArgumentParser(description='Framework TP6 - planeamiento de caminos')
    parser.add_argument('--algorithm',
                        choices=['apf', 'dijkstra', 'astar', 'thetastar', 'rrt', 'rrtstar', 'all'],
                        help='Algoritmo a ejecutar. Si se omite, se usa el selector interactivo original.')
    parser.add_argument('--no-show', action='store_true',
                        help='No abrir ventanas; util para generar resultados en batch.')
    parser.add_argument('--results-dir', default=str(Path(__file__).resolve().parent.parent / 'resultados'),
                        help='Carpeta donde guardar figuras y metricas.')
    parser.add_argument('--heuristic-weight', type=float, default=1.0,
                        help='Peso multiplicativo de la heuristica para A*.')
    parser.add_argument('--seed', type=int, default=0,
                        help='Semilla para RRT y RRT*.')
    parser.add_argument('--rrtstar-nodes', type=int, default=2500,
                        help='Iteraciones maximas de RRT*. Mas iteraciones pueden mejorar el costo, pero tardan mas.')
    return parser.parse_args()


def main():
    args = parse_args()
    occ_map = load_map()
    start = np.array([44, 66], dtype=np.int32)
    goal = np.array([80, 30], dtype=np.int32)

    if args.algorithm is None:
        seleccion = int(input("Seleccione Algoritmo: 1:APF | 2:A* | 3:Dijkstra | 4:Theta* | 5:RRT | 6:RRT* :   "))
        selector = {
            1: 'apf',
            2: 'astar',
            3: 'dijkstra',
            4: 'thetastar',
            5: 'rrt',
            6: 'rrtstar',
        }
        args.algorithm = selector.get(seleccion)
        if args.algorithm is None:
            raise ValueError("Seleccion invalida.")

    metrics = run_selected_algorithm(args, occ_map, start, goal)
    write_metrics(metrics, args.results_dir)


if __name__ == "__main__":
    main()
